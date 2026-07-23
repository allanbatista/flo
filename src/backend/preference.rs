//! Backend selection at init only (no runtime switch).

use std::env;
use std::fmt;
use std::str::FromStr;

/// How the app wants a backend chosen. Resolved once at startup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendPreference {
    /// Prefer Vulkan when available, else OpenGL.
    #[default]
    Auto,
    Vulkan,
    OpenGl,
}

/// Concrete backend after resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Vulkan,
    OpenGl,
}

impl fmt::Display for BackendPreference {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Vulkan => write!(f, "vulkan"),
            Self::OpenGl => write!(f, "opengl"),
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vulkan => write!(f, "vulkan"),
            Self::OpenGl => write!(f, "opengl"),
        }
    }
}

impl FromStr for BackendPreference {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "vulkan" | "vk" | "ash" => Ok(Self::Vulkan),
            "opengl" | "gl" | "glow" => Ok(Self::OpenGl),
            other => Err(format!(
                "unknown backend '{other}' (expected auto|vulkan|opengl)"
            )),
        }
    }
}

/// Preference after applying `FLO_BACKEND` env override (if set).
pub fn preference_from_env(fallback: BackendPreference) -> BackendPreference {
    match env::var("FLO_BACKEND") {
        Ok(value) => match value.parse() {
            Ok(pref) => pref,
            Err(err) => {
                eprintln!("flo: {err}; using {fallback}");
                fallback
            }
        },
        Err(_) => fallback,
    }
}

/// Resolve preference to a concrete backend given compile-time features.
///
/// Auto: Vulkan if the feature is on, else OpenGL if on.
/// Explicit choice fails if the feature was not compiled in.
pub fn resolve_backend(pref: BackendPreference) -> Result<BackendKind, String> {
    let pref = preference_from_env(pref);
    match pref {
        BackendPreference::Vulkan => {
            if cfg!(feature = "vulkan") {
                Ok(BackendKind::Vulkan)
            } else {
                Err("backend Vulkan requested but feature `vulkan` is disabled".into())
            }
        }
        BackendPreference::OpenGl => {
            if cfg!(feature = "opengl") {
                Ok(BackendKind::OpenGl)
            } else {
                Err("backend OpenGL requested but feature `opengl` is disabled".into())
            }
        }
        BackendPreference::Auto => {
            if cfg!(feature = "vulkan") {
                Ok(BackendKind::Vulkan)
            } else if cfg!(feature = "opengl") {
                Ok(BackendKind::OpenGl)
            } else {
                Err("no render backend feature enabled (enable `vulkan` and/or `opengl`)".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_preference() {
        assert_eq!("auto".parse::<BackendPreference>().unwrap(), BackendPreference::Auto);
        assert_eq!("vulkan".parse::<BackendPreference>().unwrap(), BackendPreference::Vulkan);
        assert_eq!("gl".parse::<BackendPreference>().unwrap(), BackendPreference::OpenGl);
        assert!("metal".parse::<BackendPreference>().is_err());
    }

    #[test]
    fn resolve_explicit_compiled_backends() {
        // default features in this crate include vulkan
        let kind = resolve_backend(BackendPreference::Vulkan);
        #[cfg(feature = "vulkan")]
        assert_eq!(kind.unwrap(), BackendKind::Vulkan);
        #[cfg(not(feature = "vulkan"))]
        assert!(kind.is_err());
    }
}
