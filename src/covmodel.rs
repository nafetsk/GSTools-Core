//! Runtime covariance models.
//!
//! A [`CovModel`] is created with one constructor per model
//! ([`CovModel::gaussian`], [`CovModel::exponential`], [`CovModel::matern`],
//! [`CovModel::spherical`]), which validates the parameters and precomputes
//! what would otherwise be recomputed on every one of the O(n²) pairwise
//! evaluations needed to fill a kriging LHS/RHS: for Matérn `sqrt(nu)` and
//! the constant log-prefactor.
//!
//! Formulas follow gstools' own `CovModel.cor` convention exactly (see
//! `gstools/covmodel/models.py`): `correlation(r) = cor(r / len_rescaled)`,
//! `covariance(r) = var * correlation(r)`. The length scale is passed
//! already rescaled, `len_rescaled = len_scale / rescale` (gstools'
//! `CovModel.len_rescaled`), so a custom rescale factor needs no extra
//! handling here.

use std::f64::consts::LN_2;
use std::fmt;

/// Invalid parameter of a covariance model (holds the rejected value).
#[derive(Debug, Clone, PartialEq)]
pub enum ModelError {
    /// `var` is not finite and `>= 0`
    InvalidVar(f64),
    /// `len_rescaled` is not finite and `> 0`
    InvalidLenRescaled(f64),
    /// `nugget` is not finite and `>= 0`
    InvalidNugget(f64),
    /// `nu` is not finite and `> 0`
    InvalidNu(f64),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidVar(v) => write!(f, "var must be finite and >= 0, got {v}"),
            Self::InvalidLenRescaled(v) => {
                write!(f, "len_rescaled must be finite and > 0, got {v}")
            }
            Self::InvalidNugget(v) => write!(f, "nugget must be finite and >= 0, got {v}"),
            Self::InvalidNu(v) => write!(f, "nu must be finite and > 0, got {v}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Distances (isometrized, Euclidean) up to this value count as zero for
/// the nugget at the origin ([`CovModel::cov_nugget`],
/// [`CovModel::variogram`]). Same as gstools, which uses `np.isclose(r, 0)`
/// (default `atol = 1e-8`).
pub const ZERO_DIST_TOL: f64 = 1e-8;

/// A validated covariance model. Distances are isotropic (positions already
/// isometrized). The fields are private, so a model can only be created by
/// the constructors and the precomputed values always match the parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct CovModel {
    /// variance (sill without nugget)
    var: f64,
    /// `len_scale / rescale`, the length scale the model function uses
    len_rescaled: f64,
    /// nugget
    nugget: f64,
    /// the model function and its precomputed constants
    kind: Kind,
}

/// The model function of a [`CovModel`].
#[derive(Debug, Clone, PartialEq)]
enum Kind {
    /// `cor(h) = exp(-h^2)`
    Gaussian,
    /// `cor(h) = exp(-h)`
    Exponential,
    /// `cor(h) = 2^(1-nu)/Gamma(nu) * (sqrt(nu) h)^nu * K_nu(sqrt(nu) h)`
    Matern {
        /// smoothness parameter
        nu: f64,
        /// `sqrt(nu)`
        sqrt_nu: f64,
        /// `ln(2^(1-nu) / Gamma(nu)) = (1 - nu) ln 2 - ln Gamma(nu)`
        log_prefactor: f64,
    },
    /// `cor(h) = 1 - 1.5 h + 0.5 h^3` for `h < 1`, else 0
    Spherical,
}

/// Matérn normalized correlation function, following gstools'
/// `Matern.cor` (`gstools/covmodel/models.py`) term for term:
/// `cor(h) = 2^(1-nu)/Gamma(nu) * (sqrt(nu) h)^nu * K_nu(sqrt(nu) h)`,
/// evaluated via a single `exp(...)` of the log-transformed prefactor to
/// avoid overflow in `Gamma(nu)` for large `nu`, and via the Gaussian
/// far-field approximation for `nu > 20` where the exact term underflows.
fn matern_cor(nu: f64, sqrt_nu: f64, log_prefactor: f64, h: f64) -> f64 {
    // for nu > 20 we just use the gaussian model
    if nu > 20.0 {
        return (-(h / 2.0).powi(2)).exp();
    }
    if h <= 0.0 {
        return 1.0;
    }
    // calculate by log-transformation to prevent numerical errors
    let x = sqrt_nu * h;
    let res = (log_prefactor + nu * x.ln()).exp() * scirs2_special::kv(nu, x);
    // if nu >> 1 we get errors for the farfield, there 0 is approached;
    // covariance is positive
    if res.is_finite() {
        res.max(0.0)
    } else {
        0.0
    }
}

impl CovModel {
    /// Gaussian model, `cor(h) = exp(-h^2)`.
    pub fn gaussian(var: f64, len_rescaled: f64, nugget: f64) -> Result<Self, ModelError> {
        Self::new(var, len_rescaled, nugget, Kind::Gaussian)
    }

    /// Exponential model, `cor(h) = exp(-h)`.
    pub fn exponential(var: f64, len_rescaled: f64, nugget: f64) -> Result<Self, ModelError> {
        Self::new(var, len_rescaled, nugget, Kind::Exponential)
    }

    /// Matérn model with smoothness `nu > 0`.
    pub fn matern(var: f64, len_rescaled: f64, nugget: f64, nu: f64) -> Result<Self, ModelError> {
        if !(nu.is_finite() && nu > 0.0) {
            return Err(ModelError::InvalidNu(nu));
        }
        let kind = Kind::Matern {
            nu,
            sqrt_nu: nu.sqrt(),
            log_prefactor: (1.0 - nu) * LN_2 - scirs2_special::loggamma(nu),
        };
        Self::new(var, len_rescaled, nugget, kind)
    }

    /// Spherical model with compact support,
    /// `cor(h) = 1 - 1.5 h + 0.5 h^3` for `h < 1`, else 0.
    pub fn spherical(var: f64, len_rescaled: f64, nugget: f64) -> Result<Self, ModelError> {
        Self::new(var, len_rescaled, nugget, Kind::Spherical)
    }

    /// Validate the parameters shared by all models.
    fn new(var: f64, len_rescaled: f64, nugget: f64, kind: Kind) -> Result<Self, ModelError> {
        // written as `!(valid)` so that NaN is rejected as well (every
        // comparison with NaN is false)
        if !(var.is_finite() && var >= 0.0) {
            return Err(ModelError::InvalidVar(var));
        }
        if !(len_rescaled.is_finite() && len_rescaled > 0.0) {
            return Err(ModelError::InvalidLenRescaled(len_rescaled));
        }
        if !(nugget.is_finite() && nugget >= 0.0) {
            return Err(ModelError::InvalidNugget(nugget));
        }
        Ok(Self {
            var,
            len_rescaled,
            nugget,
            kind,
        })
    }

    /// Normalized correlation function, `correlation(0) = 1`.
    pub fn correlation(&self, r: f64) -> f64 {
        let h = r.abs() / self.len_rescaled;
        match self.kind {
            Kind::Gaussian => (-(h * h)).exp(),
            Kind::Exponential => (-h).exp(),
            Kind::Matern {
                nu,
                sqrt_nu,
                log_prefactor,
            } => matern_cor(nu, sqrt_nu, log_prefactor, h),
            Kind::Spherical => {
                // compact support: the polynomial is exactly 0 at h = 1
                let h = h.min(1.0);
                1.0 - 1.5 * h + 0.5 * h * h * h
            }
        }
    }

    /// `covariance(r) = var * correlation(r)`.
    pub fn covariance(&self, r: f64) -> f64 {
        self.var * self.correlation(r)
    }

    /// Isotropic variogram respecting the nugget at `r = 0` (matches
    /// gstools' `vario_nugget`: exactly 0 at the origin, `var + nugget -
    /// covariance(r)` elsewhere). `|r| <= ZERO_DIST_TOL` counts as the
    /// origin, as in gstools.
    pub fn variogram(&self, r: f64) -> f64 {
        if r.abs() <= ZERO_DIST_TOL {
            0.0
        } else {
            self.sill() - self.covariance(r)
        }
    }

    /// Sill: `var + nugget`, i.e. `covariance(0)` including the nugget
    /// (matches gstools' `cov_nugget` at `r = 0`).
    pub fn sill(&self) -> f64 {
        self.var + self.nugget
    }

    /// `covariance(r)`, except at `r = 0` where the nugget is added back
    /// in (matches gstools' `cov_nugget`: `sill()` at the origin,
    /// `covariance(r)` everywhere else). Used for the "exact" kriging
    /// variant, where a target point coinciding with a conditioning point
    /// must reproduce that point's value exactly. `|r| <= ZERO_DIST_TOL`
    /// counts as the origin, as in gstools.
    pub fn cov_nugget(&self, r: f64) -> f64 {
        if r.abs() <= ZERO_DIST_TOL {
            self.sill()
        } else {
            self.covariance(r)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(model: Result<CovModel, ModelError>) -> CovModel {
        model.expect("valid parameters")
    }

    #[test]
    fn correlation_is_one_at_origin() {
        for spec in [
            CovModel::gaussian(2.0, 3.0, 0.1),
            CovModel::exponential(2.0, 3.0, 0.1),
            CovModel::matern(2.0, 3.0, 0.1, 2.5),
            CovModel::spherical(2.0, 3.0, 0.1),
        ] {
            let model = build(spec);
            assert!((model.correlation(0.0) - 1.0).abs() < 1e-12);
            assert!((model.covariance(0.0) - model.var).abs() < 1e-12);
        }
    }

    #[test]
    fn matern_half_integer_matches_hand_derived_closed_forms() {
        // cor(h) = P_n(x) * exp(-x), x = sqrt(nu) * h, len_rescaled = 1 so
        // r = h directly.
        type ClosedForm = fn(f64) -> f64;
        let cases: [(f64, ClosedForm); 3] = [
            (0.5, |x| (-x).exp()),
            (1.5, |x| (1.0 + x) * (-x).exp()),
            (2.5, |x| (1.0 + x + x * x / 3.0) * (-x).exp()),
        ];
        for (nu, closed_form) in cases {
            let model = build(CovModel::matern(1.0, 1.0, 0.0, nu));
            for h in [0.1, 0.5, 1.0, 2.0, 5.0] {
                let x = nu.sqrt() * h;
                let expected = closed_form(x);
                let got = model.correlation(h);
                assert!(
                    (got - expected).abs() < 1e-10,
                    "nu={nu} h={h}: got {got}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn matern_matches_gstools_reference_for_arbitrary_nu() {
        // Reference values from gstools' own `Matern.cor` (scipy.special
        // loggamma/kv), computed independently in Python. `nu=25.0` exceeds
        // the nu > 20 cutoff, so it exercises the Gaussian far-field
        // fallback branch instead of loggamma/kv.
        let cases: [(f64, [(f64, f64); 5]); 4] = [
            (
                0.3,
                [
                    (0.1, 0.833946507020263),
                    (0.5, 0.5818747118092827),
                    (1.0, 0.40558180689489187),
                    (2.0, 0.21171026561635017),
                    (5.0, 0.0350803447153922),
                ],
            ),
            (
                1.3,
                [
                    (0.1, 0.9913055665037315),
                    (0.5, 0.8601699813844405),
                    (1.0, 0.6366803171828707),
                    (2.0, 0.2917074599714008),
                    (5.0, 0.01714790657015862),
                ],
            ),
            (
                3.7,
                [
                    (0.1, 0.996583355039885),
                    (0.5, 0.9196887797390918),
                    (1.0, 0.727966937380819),
                    (2.0, 0.3296887012120744),
                    (5.0, 0.00832512681464761),
                ],
            ),
            (
                25.0,
                [
                    (0.1, 0.9975031223974601),
                    (0.5, 0.9394130628134758),
                    (1.0, 0.7788007830714049),
                    (2.0, 0.36787944117144233),
                    (5.0, 0.0019304541362277093),
                ],
            ),
        ];
        for (nu, points) in cases {
            let model = build(CovModel::matern(1.0, 1.0, 0.0, nu));
            for (h, expected) in points {
                let got = model.correlation(h);
                assert!(
                    (got - expected).abs() < 1e-9,
                    "nu={nu} h={h}: got {got}, expected {expected}"
                );
            }
        }
    }
    #[test]
    fn spherical_matches_reference() {
        // cor(h) = 1 - 1.5 h + 0.5 h^3 for h < 1, else 0; with
        // len_rescaled = 2 the support ends at r = 2.
        let model = build(CovModel::spherical(1.0, 2.0, 0.0));
        let cases = [
            (0.5, 0.6328125),
            (1.0, 0.3125),
            (-1.0, 0.3125),
            (1.8, 0.0145),
            (2.0, 0.0),
            (4.0, 0.0),
            (100.0, 0.0),
        ];
        for (r, expected) in cases {
            let got = model.correlation(r);
            assert!(
                (got - expected).abs() < 1e-12,
                "r={r}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn spherical_covariance_and_variogram_reach_sill_at_range() {
        let model = build(CovModel::spherical(2.0, 3.0, 0.5));
        assert!((model.covariance(1.5) - 2.0 * 0.3125).abs() < 1e-12);
        assert_eq!(model.covariance(3.0), 0.0);
        assert_eq!(model.covariance(10.0), 0.0);
        assert_eq!(model.variogram(0.0), 0.0);
        assert!((model.variogram(10.0) - model.sill()).abs() < 1e-12);
        assert!((model.cov_nugget(0.0) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn constructors_precompute_the_model_constants() {
        // the length scale is taken as given (rescaled on the Python side)
        for model in [
            CovModel::gaussian(1.5, 4.0, 0.2),
            CovModel::exponential(1.5, 4.0, 0.2),
            CovModel::spherical(1.5, 4.0, 0.2),
            CovModel::matern(1.5, 4.0, 0.2, 1.3),
        ] {
            let model = build(model);
            assert_eq!(
                (model.var, model.len_rescaled, model.nugget),
                (1.5, 4.0, 0.2)
            );
        }
        // Matérn: ln(2^(1-nu) / Gamma(nu)), Gamma(2.5) = 3 sqrt(pi) / 4
        let model = build(CovModel::matern(1.0, 1.0, 0.0, 2.5));
        let Kind::Matern {
            sqrt_nu,
            log_prefactor,
            ..
        } = model.kind
        else {
            panic!("not a Matérn model");
        };
        assert_eq!(sqrt_nu, 2.5f64.sqrt());
        let expected = (2f64.powf(-1.5) / (3.0 * std::f64::consts::PI.sqrt() / 4.0)).ln();
        assert!((log_prefactor - expected).abs() < 1e-14);
    }

    #[test]
    fn spherical_rejects_invalid_len_rescaled() {
        let err = CovModel::spherical(1.0, 0.0, 0.0).unwrap_err();
        assert_eq!(err, ModelError::InvalidLenRescaled(0.0));
    }

    #[test]
    fn rejects_non_positive_nu() {
        for nu in [0.0, -1.5] {
            let err = CovModel::matern(1.0, 1.0, 0.0, nu).unwrap_err();
            assert_eq!(err, ModelError::InvalidNu(nu));
        }
    }

    #[test]
    fn rejects_nan_and_infinite_parameters() {
        let exponential = CovModel::exponential;
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(matches!(
                exponential(bad, 1.0, 0.0),
                Err(ModelError::InvalidVar(_))
            ));
            assert!(matches!(
                exponential(1.0, bad, 0.0),
                Err(ModelError::InvalidLenRescaled(_))
            ));
            assert!(matches!(
                exponential(1.0, 1.0, bad),
                Err(ModelError::InvalidNugget(_))
            ));
            assert!(matches!(
                CovModel::matern(1.0, 1.0, 0.0, bad),
                Err(ModelError::InvalidNu(_))
            ));
        }
    }

    #[test]
    fn nugget_at_origin_uses_the_gstools_tolerance() {
        // gstools treats |r| <= 1e-8 as the origin (np.isclose(r, 0))
        let model = build(CovModel::exponential(1.0, 2.0, 0.3));
        for r in [0.0, 1e-12, -1e-12, ZERO_DIST_TOL] {
            assert_eq!(model.cov_nugget(r), model.sill());
            assert_eq!(model.variogram(r), 0.0);
        }
        let r = 2.0 * ZERO_DIST_TOL;
        assert_eq!(model.cov_nugget(r), model.covariance(r));
        assert!(model.variogram(r) > 0.3);
    }

    #[test]
    fn correlation_decays_with_distance() {
        let model = build(CovModel::gaussian(1.0, 5.0, 0.0));
        assert!(model.correlation(1.0) > model.correlation(5.0));
        assert!(model.correlation(5.0) > model.correlation(20.0));
        assert!(model.correlation(100.0) < 1e-6);
    }

    #[test]
    fn variogram_is_zero_at_origin_even_with_nugget() {
        let model = build(CovModel::exponential(1.0, 2.0, 0.3));
        assert_eq!(model.variogram(0.0), 0.0);
        assert!((model.sill() - 1.3).abs() < 1e-12);
    }
}
