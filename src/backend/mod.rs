//! Render backends: Vulkan (ash) and OpenGL (glow).

pub mod egui_bridge;
pub mod flo_components;
pub mod preference;
pub mod renderer;
pub mod scene_render;

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(feature = "opengl")]
pub mod opengl;

pub use preference::{
    engine_from_env, preference_from_env, resolve_backend, BackendKind, BackendPreference,
    RenderEngine,
};
pub use renderer::FloRenderer;
pub use scene_render::FloSceneRenderer;
