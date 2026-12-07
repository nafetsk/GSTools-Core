//! Wire format for covariance models: exactly what comes in over JSON.
//!
//! Mirrors the parameter names gstools itself uses (`var`, `len_scale`,
//! `nugget`, `nu`), so a small `to_dict()` on the Python side would produce
//! compatible JSON directly. No validation happens here — a `CovModelSpec`
//! is just "what the wire said", turned into a usable [`crate::covmodel::CovModel`]
//! via [`crate::covmodel::CovModel::build`].

use serde::{Deserialize, Serialize};

/// A covariance model as sent over JSON, tagged by `"type"`
/// (`"gaussian"`, `"exponential"`, `"matern"`, `"spherical"`).
///
/// `len_scale` is the length scale with the model's *default* rescale
/// factor still to be applied (as gstools' `len_scale` with the default
/// `rescale`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CovModelSpec {
    /// Gaussian model, `cor(h) = exp(-h^2)`.
    Gaussian {
        /// variance (sill without nugget)
        var: f64,
        /// length scale
        len_scale: f64,
        /// nugget
        nugget: f64,
    },
    /// Exponential model, `cor(h) = exp(-h)`.
    Exponential {
        /// variance (sill without nugget)
        var: f64,
        /// length scale
        len_scale: f64,
        /// nugget
        nugget: f64,
    },
    /// Matérn model with smoothness `nu`.
    Matern {
        /// variance (sill without nugget)
        var: f64,
        /// length scale
        len_scale: f64,
        /// nugget
        nugget: f64,
        /// smoothness parameter
        nu: f64,
    },
    /// Spherical model with compact support.
    Spherical {
        /// variance (sill without nugget)
        var: f64,
        /// length scale
        len_scale: f64,
        /// nugget
        nugget: f64,
    },
}
