//! Render backends: Vulkan (ash) and OpenGL (glow).

pub mod preference;
pub mod renderer;

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(feature = "opengl")]
pub mod opengl;

pub use preference::{resolve_backend, BackendKind, BackendPreference};
pub use renderer::FloRenderer;
