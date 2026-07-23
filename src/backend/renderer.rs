//! Facade over backend renderers. Selection is fixed at construction.

use bevy::prelude::*;
use bevy::window::RawHandleWrapperHolder;

use super::{resolve_backend, BackendKind, BackendPreference};

#[cfg(feature = "vulkan")]
use super::vulkan::VulkanRenderer;

#[cfg(feature = "opengl")]
use super::opengl::OpenGlRenderer;

/// Active GPU renderer for this app instance (init-only backend choice).
#[derive(Resource)]
pub enum FloRenderer {
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanRenderer),
    #[cfg(feature = "opengl")]
    OpenGl(OpenGlRenderer),
}

impl FloRenderer {
    pub fn backend_kind(&self) -> BackendKind {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => BackendKind::Vulkan,
            #[cfg(feature = "opengl")]
            Self::OpenGl(_) => BackendKind::OpenGl,
        }
    }

    /// Create a simple triangle/cube style pipeline on the resolved backend.
    pub fn new_simple(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        vert_shader_path: &str,
        frag_shader_path: &str,
        vertex_count: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: backend = {kind}");
        match kind {
            BackendKind::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    let path_v = map_shader_path(kind, vert_shader_path);
                    let path_f = map_shader_path(kind, frag_shader_path);
                    return Ok(Self::Vulkan(VulkanRenderer::new_simple(
                        window_handle,
                        &path_v,
                        &path_f,
                        vertex_count,
                    )?));
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = (window_handle, vert_shader_path, frag_shader_path, vertex_count);
                    Err("Vulkan feature disabled".into())
                }
            }
            BackendKind::OpenGl => {
                let _ = (window_handle, vert_shader_path, frag_shader_path, vertex_count);
                #[cfg(feature = "opengl")]
                {
                    Err("OpenGL backend not implemented yet (phase 2)".into())
                }
                #[cfg(not(feature = "opengl"))]
                {
                    Err("OpenGL feature disabled".into())
                }
            }
        }
    }

    pub fn render_frame(&mut self) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.render_frame(),
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.render_frame(),
        }
    }

    #[cfg(feature = "vulkan")]
    pub fn as_vulkan_mut(&mut self) -> Option<&mut VulkanRenderer> {
        match self {
            Self::Vulkan(r) => Some(r),
            #[cfg(feature = "opengl")]
            Self::OpenGl(_) => None,
        }
    }
}

/// Map legacy `shaders/foo.spv` paths when backends diverge later.
#[allow(dead_code)] // used by OpenGL path once phase 2 lands; Vulkan already calls it
fn map_shader_path(kind: BackendKind, path: &str) -> String {
    match kind {
        BackendKind::Vulkan => {
            // Prefer shaders/vulkan/ if present; fall back to legacy shaders/
            let under_vulkan = path.replacen("shaders/", "shaders/vulkan/", 1);
            if std::path::Path::new(&under_vulkan).exists() {
                under_vulkan
            } else {
                path.to_string()
            }
        }
        BackendKind::OpenGl => path
            .replacen("shaders/", "shaders/opengl/", 1)
            .replace(".spv", ""),
    }
}
