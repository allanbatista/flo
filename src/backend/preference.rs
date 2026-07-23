//! Engine + GPU backend selection at init only (no runtime switch).

use std::env;
use std::fmt;
use std::str::FromStr;

/// High-level render engine: Bevy wgpu vs Flo (Vulkan/OpenGL).
/// Chosen via env `BACKEND=bevy|flo` (default: flo).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RenderEngine {
    /// Flo ash/glow path (extract Bevy scene → custom GPU).
    #[default]
    Flo,
    /// Stock Bevy wgpu / PBR path.
    Bevy,
}

impl fmt::Display for RenderEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Flo => write!(f, "flo"),
            Self::Bevy => write!(f, "bevy"),
        }
    }
}

impl FromStr for RenderEngine {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "flo" | "native" | "custom" => Ok(Self::Flo),
            "bevy" | "wgpu" => Ok(Self::Bevy),
            other => Err(format!(
                "unknown BACKEND '{other}' (expected bevy|flo)"
            )),
        }
    }
}

/// GPU API under Flo engine. Resolved once at startup via `FLO_BACKEND`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendPreference {
    /// Prefer Vulkan when available, else OpenGL.
    #[default]
    Auto,
    Vulkan,
    OpenGl,
}

/// Concrete GPU backend after resolution.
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
                "unknown FLO_BACKEND '{other}' (expected auto|vulkan|opengl)"
            )),
        }
    }
}

/// `BACKEND` env → engine (fallback if unset/invalid).
pub fn engine_from_env(fallback: RenderEngine) -> RenderEngine {
    match env::var("BACKEND") {
        Ok(value) => match value.parse() {
            Ok(engine) => engine,
            Err(err) => {
                eprintln!("flo: {err}; using {fallback}");
                fallback
            }
        },
        Err(_) => fallback,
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
        assert_eq!("vk".parse::<BackendPreference>().unwrap(), BackendPreference::Vulkan);
        assert_eq!("gl".parse::<BackendPreference>().unwrap(), BackendPreference::OpenGl);
        assert_eq!("opengl".parse::<BackendPreference>().unwrap(), BackendPreference::OpenGl);
        assert_eq!("glow".parse::<BackendPreference>().unwrap(), BackendPreference::OpenGl);
        assert!("metal".parse::<BackendPreference>().is_err());
    }

    #[test]
    fn parse_engine() {
        assert_eq!("flo".parse::<RenderEngine>().unwrap(), RenderEngine::Flo);
        assert_eq!("bevy".parse::<RenderEngine>().unwrap(), RenderEngine::Bevy);
        assert_eq!("wgpu".parse::<RenderEngine>().unwrap(), RenderEngine::Bevy);
        assert!("metal".parse::<RenderEngine>().is_err());
    }

    #[test]
    fn resolve_explicit_compiled_backends() {
        let kind = resolve_backend(BackendPreference::Vulkan);
        #[cfg(feature = "vulkan")]
        assert_eq!(kind.unwrap(), BackendKind::Vulkan);
        #[cfg(not(feature = "vulkan"))]
        assert!(kind.is_err());

        let kind_gl = resolve_backend(BackendPreference::OpenGl);
        #[cfg(feature = "opengl")]
        assert_eq!(kind_gl.unwrap(), BackendKind::OpenGl);
        #[cfg(not(feature = "opengl"))]
        assert!(kind_gl.is_err());
    }

    #[test]
    fn resolve_auto_prefers_vulkan_when_compiled() {
        // Clear env so Auto is pure feature resolution.
        // SAFETY: tests run single-threaded for this env mutation; restore after.
        let prev = std::env::var("FLO_BACKEND").ok();
        std::env::remove_var("FLO_BACKEND");
        let kind = resolve_backend(BackendPreference::Auto).expect("auto must resolve");
        #[cfg(feature = "vulkan")]
        assert_eq!(kind, BackendKind::Vulkan);
        #[cfg(all(not(feature = "vulkan"), feature = "opengl"))]
        assert_eq!(kind, BackendKind::OpenGl);
        match prev {
            Some(v) => std::env::set_var("FLO_BACKEND", v),
            None => std::env::remove_var("FLO_BACKEND"),
        }
    }

    #[test]
    fn env_override_changes_preference() {
        let prev = std::env::var("FLO_BACKEND").ok();
        std::env::set_var("FLO_BACKEND", "opengl");
        assert_eq!(
            preference_from_env(BackendPreference::Vulkan),
            BackendPreference::OpenGl
        );
        std::env::set_var("FLO_BACKEND", "vulkan");
        assert_eq!(
            preference_from_env(BackendPreference::OpenGl),
            BackendPreference::Vulkan
        );
        match prev {
            Some(v) => std::env::set_var("FLO_BACKEND", v),
            None => std::env::remove_var("FLO_BACKEND"),
        }
    }
}
