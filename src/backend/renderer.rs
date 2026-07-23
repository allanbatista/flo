//! Facade over backend renderers. Selection is fixed at construction.

use bevy::window::RawHandleWrapperHolder;

use bevy::math::Mat4;

use crate::scene::mesh::{MeshData, Vertex};
use crate::scene::mesh_textured::TexturedMeshData;
use crate::scene::skinned_mesh::SkinnedMeshData;
use crate::scene::texture_data::TextureData;

use super::{resolve_backend, BackendKind, BackendPreference};

#[cfg(feature = "vulkan")]
use super::vulkan::VulkanRenderer;

#[cfg(feature = "opengl")]
use super::opengl::OpenGlRenderer;

/// Active GPU renderer for this app instance (init-only backend choice).
///
/// Prefer storing as a **non-send** resource (`world.insert_non_send_resource`) so
/// OpenGL systems always run on the main thread. Vulkan also works as a normal
/// [`Resource`], but non-send is the portable path for both backends.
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
        // Surface size fallback matches FloWindowConfig default.
        Self::new_simple_with_size(
            preference,
            window_handle,
            vert_shader_path,
            frag_shader_path,
            vertex_count,
            2560,
            1440,
        )
    }

    pub fn new_simple_with_size(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        vert_shader_path: &str,
        frag_shader_path: &str,
        vertex_count: u32,
        width: u32,
        height: u32,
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
                    let _ = (
                        window_handle,
                        vert_shader_path,
                        frag_shader_path,
                        vertex_count,
                        width,
                        height,
                    );
                    Err("Vulkan feature disabled".into())
                }
            }
            BackendKind::OpenGl => {
                #[cfg(feature = "opengl")]
                {
                    let path_v = map_shader_path(kind, vert_shader_path);
                    let path_f = map_shader_path(kind, frag_shader_path);
                    return Ok(Self::OpenGl(OpenGlRenderer::new_simple(
                        window_handle,
                        &path_v,
                        &path_f,
                        vertex_count,
                        width,
                        height,
                    )?));
                }
                #[cfg(not(feature = "opengl"))]
                {
                    let _ = (
                        window_handle,
                        vert_shader_path,
                        frag_shader_path,
                        vertex_count,
                        width,
                        height,
                    );
                    Err("OpenGL feature disabled".into())
                }
            }
        }
    }

    /// Textured single mesh (grapes).
    pub fn new_textured(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        texture: &TextureData,
        width: u32,
        height: u32,
        front_ccw: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: backend = {kind}");
        match kind {
            BackendKind::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    let temp_path = "/tmp/flo_texture.png";
                    save_texture_png(texture, temp_path)?;
                    let face = if front_ccw {
                        ash::vk::FrontFace::COUNTER_CLOCKWISE
                    } else {
                        ash::vk::FrontFace::CLOCKWISE
                    };
                    return Ok(Self::Vulkan(VulkanRenderer::new_textured_with_winding(
                        window_handle,
                        "shaders/mesh_textured.vert.spv",
                        "shaders/mesh_textured.frag.spv",
                        &mesh.vertices,
                        &mesh.indices,
                        vec![Vertex::get_binding_description()],
                        Vertex::get_attribute_descriptions(),
                        temp_path,
                        1,
                        Some(face),
                    )?));
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = (window_handle, mesh, texture, width, height, front_ccw);
                    Err("Vulkan feature disabled".into())
                }
            }
            BackendKind::OpenGl => {
                #[cfg(feature = "opengl")]
                {
                    let _ = (width, height); // used below
                    return Ok(Self::OpenGl(OpenGlRenderer::new_textured(
                        window_handle,
                        mesh,
                        texture,
                        width,
                        height,
                        front_ccw,
                    )?));
                }
                #[cfg(not(feature = "opengl"))]
                {
                    let _ = (window_handle, mesh, texture, width, height, front_ccw);
                    Err("OpenGL feature disabled".into())
                }
            }
        }
    }

    /// Textured GPU-instanced mesh (grapes_1000).
    pub fn new_textured_instanced(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        texture: Option<&TextureData>,
        instance_positions: &[[f32; 3]],
        width: u32,
        height: u32,
        front_ccw: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: backend = {kind}");
        match kind {
            BackendKind::Vulkan => {
                #[cfg(feature = "vulkan")]
                {
                    let face = if front_ccw {
                        ash::vk::FrontFace::COUNTER_CLOCKWISE
                    } else {
                        ash::vk::FrontFace::CLOCKWISE
                    };
                    let path_owned;
                    let path = if let Some(tex) = texture {
                        path_owned = "/tmp/flo_texture_instanced.png".to_string();
                        save_texture_png(tex, &path_owned)?;
                        Some(path_owned.as_str())
                    } else {
                        None
                    };
                    let (vert, frag) = if path.is_some() {
                        (
                            "shaders/mesh_textured_instanced.vert.spv",
                            "shaders/mesh_textured.frag.spv",
                        )
                    } else {
                        ("shaders/mesh_instanced.vert.spv", "shaders/mesh.frag.spv")
                    };
                    return Ok(Self::Vulkan(
                        VulkanRenderer::new_textured_instanced_with_winding(
                            window_handle,
                            vert,
                            frag,
                            mesh,
                            path,
                            instance_positions,
                            Some(face),
                        )?,
                    ));
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    let _ = (
                        window_handle,
                        mesh,
                        texture,
                        instance_positions,
                        width,
                        height,
                        front_ccw,
                    );
                    Err("Vulkan feature disabled".into())
                }
            }
            BackendKind::OpenGl => {
                #[cfg(feature = "opengl")]
                {
                    return Ok(Self::OpenGl(OpenGlRenderer::new_textured_instanced(
                        window_handle,
                        mesh,
                        texture,
                        instance_positions,
                        width,
                        height,
                        front_ccw,
                    )?));
                }
                #[cfg(not(feature = "opengl"))]
                {
                    let _ = (
                        window_handle,
                        mesh,
                        texture,
                        instance_positions,
                        width,
                        height,
                        front_ccw,
                    );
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

    pub fn render_frame_instanced(&mut self) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.render_frame_instanced(),
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.render_frame_instanced(),
        }
    }

    pub fn new_from_mesh_data(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: backend = {kind}");
        match kind {
            #[cfg(feature = "vulkan")]
            BackendKind::Vulkan => Ok(Self::Vulkan(VulkanRenderer::new_from_mesh_data(
                window_handle,
                "shaders/mesh.vert.spv",
                "shaders/mesh.frag.spv",
                mesh,
                1,
            )?)),
            #[cfg(feature = "opengl")]
            BackendKind::OpenGl => Ok(Self::OpenGl(OpenGlRenderer::new_from_mesh_data(
                window_handle,
                mesh,
                width,
                height,
            )?)),
            #[allow(unreachable_patterns)]
            _ => Err("backend unavailable".into()),
        }
    }

    pub fn new_texture_array(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        mesh: &TexturedMeshData,
        textures: &[TextureData],
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: backend = {kind}");
        match kind {
            #[cfg(feature = "vulkan")]
            BackendKind::Vulkan => Ok(Self::Vulkan(VulkanRenderer::new_texture_array(
                window_handle,
                "shaders/texture_array.vert.spv",
                "shaders/texture_array.frag.spv",
                mesh,
                textures,
            )?)),
            #[cfg(feature = "opengl")]
            BackendKind::OpenGl => Ok(Self::OpenGl(OpenGlRenderer::new_texture_array(
                window_handle,
                mesh,
                textures,
                width,
                height,
            )?)),
            #[allow(unreachable_patterns)]
            _ => Err("backend unavailable".into()),
        }
    }

    pub fn new_multi_base(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: backend = {kind}");
        match kind {
            #[cfg(feature = "vulkan")]
            BackendKind::Vulkan => Ok(Self::Vulkan(VulkanRenderer::new_from_mesh_data(
                window_handle,
                "shaders/mesh.vert.spv",
                "shaders/mesh.frag.spv",
                mesh,
                1,
            )?)),
            #[cfg(feature = "opengl")]
            BackendKind::OpenGl => Ok(Self::OpenGl(OpenGlRenderer::new_multi_base(
                window_handle,
                mesh,
                width,
                height,
            )?)),
            #[allow(unreachable_patterns)]
            _ => Err("backend unavailable".into()),
        }
    }

    pub fn new_skinned(
        preference: BackendPreference,
        window_handle: &RawHandleWrapperHolder,
        mesh: &SkinnedMeshData,
        instance_positions: &[[f32; 3]],
        width: u32,
        height: u32,
    ) -> Result<(Self, usize), Box<dyn std::error::Error>> {
        let kind = resolve_backend(preference)?;
        println!("flo: backend = {kind}");
        match kind {
            #[cfg(feature = "vulkan")]
            BackendKind::Vulkan => {
                // Keep existing Vulkan mannequin bootstrap in the example; expose GL path here.
                let _ = (window_handle, mesh, instance_positions, width, height);
                Err("use VulkanRenderer path for full skinned multi-mesh on Vulkan".into())
            }
            #[cfg(feature = "opengl")]
            BackendKind::OpenGl => Ok((
                Self::OpenGl(OpenGlRenderer::new_skinned(
                    window_handle,
                    mesh,
                    instance_positions,
                    width,
                    height,
                )?),
                0,
            )),
            #[allow(unreachable_patterns)]
            _ => Err("backend unavailable".into()),
        }
    }

    pub fn add_mesh(&mut self, mesh: &MeshData) -> Result<usize, Box<dyn std::error::Error>> {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.add_mesh(mesh),
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.add_mesh(mesh),
        }
    }

    pub fn set_mesh_pipeline(&mut self, mesh_index: usize, name: &str) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.set_mesh_pipeline(mesh_index, name),
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.set_mesh_pipeline(mesh_index, name),
        }
    }

    pub fn update_mesh_transforms(&mut self, mesh_index: usize, transforms: Vec<Mat4>) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.update_mesh_transforms(mesh_index, transforms),
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.update_mesh_transforms(mesh_index, transforms),
        }
    }

    pub fn update_mesh_vertices_full(&mut self, mesh_index: usize, vertices: &[Vertex]) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.update_mesh_vertices_full(mesh_index, vertices),
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.update_mesh_vertices_full(mesh_index, vertices),
        }
    }

    pub fn render_frame_with_view_proj(&mut self, view_proj: Mat4) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => {
                let _ = r.render_frame_with_view_proj(view_proj);
            }
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.render_frame_with_view_proj(view_proj),
        }
    }

    pub fn render_frame_fluid(&mut self) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => {
                // callers should use as_vulkan_mut for full PushConstants path
            }
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.render_frame_fluid(),
        }
    }

    pub fn render_frame_with_camera_multi(&mut self, view: Mat4, proj: Mat4) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(r) => r.render_frame_with_camera_multi(view, proj),
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.render_frame_with_camera_multi(view, proj),
        }
    }

    pub fn update_skinned_joints(&mut self, joints: &[Mat4]) {
        match self {
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => {}
            #[cfg(feature = "opengl")]
            Self::OpenGl(r) => r.update_skinned_joints(joints),
        }
    }

    #[cfg(feature = "opengl")]
    pub fn initialize_egui_gl(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        match self {
            Self::OpenGl(r) => r.initialize_egui(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => Err("use Vulkan initialize_egui".into()),
        }
    }

    #[cfg(feature = "opengl")]
    pub fn get_egui_context_gl(&mut self) -> Option<&egui_legacy::Context> {
        match self {
            Self::OpenGl(r) => r.get_egui_context(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => None,
        }
    }

    #[cfg(feature = "opengl")]
    pub fn render_frame_with_egui_gl(&mut self, output: Option<egui_legacy::FullOutput>) {
        match self {
            Self::OpenGl(r) => r.render_frame_with_egui(output),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => {}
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

    #[cfg(feature = "opengl")]
    pub fn as_opengl_mut(&mut self) -> Option<&mut OpenGlRenderer> {
        match self {
            Self::OpenGl(r) => Some(r),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(_) => None,
        }
    }
}

fn save_texture_png(
    texture: &TextureData,
    path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let img: image::ImageBuffer<image::Rgba<u8>, Vec<u8>> = image::ImageBuffer::from_raw(
        texture.width,
        texture.height,
        texture.pixels.clone(),
    )
    .ok_or("invalid texture dimensions for PNG save")?;
    img.save(path)?;
    Ok(())
}

/// Map `shaders/foo.vert.spv` → backend-specific path.
fn map_shader_path(kind: BackendKind, path: &str) -> String {
    match kind {
        BackendKind::Vulkan => {
            let under_vulkan = path.replacen("shaders/", "shaders/vulkan/", 1);
            if std::path::Path::new(&under_vulkan).exists() {
                under_vulkan
            } else {
                path.to_string()
            }
        }
        BackendKind::OpenGl => {
            // shaders/triangle.vert.spv → shaders/opengl/triangle.vert
            let mapped = path
                .replacen("shaders/", "shaders/opengl/", 1)
                .replace(".spv", "");
            if std::path::Path::new(&mapped).exists() {
                mapped
            } else {
                // already a .vert/.frag path under shaders/opengl
                path.to_string()
            }
        }
    }
}
