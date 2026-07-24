//! Advanced OpenGL paths: mesh, texture-array, multi-mesh, skinned.

use std::collections::HashMap;
use std::mem;

use bevy::math::Mat4;
use bevy::window::RawHandleWrapperHolder;
use glow::HasContext;

use crate::scene::mesh::{MeshData, Vertex};
use crate::scene::mesh_textured::TexturedMeshData;
use crate::scene::skinned_mesh::{SkinnedMeshData, SkinnedVertex};
use crate::scene::texture_data::TextureData;
use crate::util::constants::CLEAR_COLOR_MAGENTA;

use super::context::GlContext;
use super::shader::{compile_program, load_shader_source};

pub struct GlGpuMesh {
    pub vao: glow::VertexArray,
    pub vbo: glow::Buffer,
    pub ebo: glow::Buffer,
    pub index_count: i32,
    pub pipeline: String,
    pub texture: Option<glow::Texture>,
    pub transform: Mat4,
}

pub struct MultiMeshState {
    pub meshes: Vec<GlGpuMesh>,
    pub programs: HashMap<String, glow::Program>,
}

pub struct TextureArrayState {
    pub vao: glow::VertexArray,
    pub vbo: glow::Buffer,
    pub ebo: glow::Buffer,
    pub index_count: i32,
    pub texture_array: glow::Texture,
    pub program: glow::Program,
    pub view_proj: Mat4,
}

pub struct SkinnedState {
    pub vao: glow::VertexArray,
    pub vbo: glow::Buffer,
    pub ebo: glow::Buffer,
    pub instance_vbo: Option<glow::Buffer>,
    pub index_count: i32,
    pub instance_count: i32,
    pub program: glow::Program,
    pub joints: Vec<Mat4>,
    pub view: Mat4,
    pub proj: Mat4,
}

pub fn create_context(
    window_handle: &RawHandleWrapperHolder,
    width: u32,
    height: u32,
) -> Result<GlContext, Box<dyn std::error::Error>> {
    let raw = window_handle.0.lock().unwrap();
    let wrapper = raw.as_ref().ok_or("window handle not available")?;
    let dh = wrapper.get_display_handle();
    let wh = wrapper.get_window_handle();
    drop(raw);
    unsafe { GlContext::new(dh, wh, width.max(1), height.max(1)) }
}

pub fn load_program(
    gl: &glow::Context,
    vert: &str,
    frag: &str,
) -> Result<glow::Program, Box<dyn std::error::Error>> {
    let vs = load_shader_source(vert)?;
    let fs = load_shader_source(frag)?;
    Ok(unsafe { compile_program(gl, &vs, &fs)? })
}

/// GL format for a logical format: (internal, format, type) for
/// uncompressed, or (compressed_internal, 0, 0) for compressed.
fn gl_format(fmt: crate::scene::texture_data::TexFormat) -> (u32, u32, u32) {
    use crate::scene::texture_data::TexFormat::*;
    // S3TC/BPTC/RGTC constants (present on desktop; checked before use).
    match fmt {
        Rgba8Unorm => (glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE),
        Rgba8UnormSrgb => (glow::SRGB8_ALPHA8, glow::RGBA, glow::UNSIGNED_BYTE),
        Bgra8Unorm => (glow::RGBA8, glow::BGRA, glow::UNSIGNED_BYTE),
        Bgra8UnormSrgb => (glow::SRGB8_ALPHA8, glow::BGRA, glow::UNSIGNED_BYTE),
        R8Unorm => (glow::R8, glow::RED, glow::UNSIGNED_BYTE),
        Rg8Unorm => (glow::RG8, glow::RG, glow::UNSIGNED_BYTE),
        R16Float => (glow::R16F, glow::RED, glow::HALF_FLOAT),
        Rg16Float => (glow::RG16F, glow::RG, glow::HALF_FLOAT),
        Rgba16Float => (glow::RGBA16F, glow::RGBA, glow::HALF_FLOAT),
        R32Float => (glow::R32F, glow::RED, glow::FLOAT),
        Rgba32Float => (glow::RGBA32F, glow::RGBA, glow::FLOAT),
        Rgb9e5Ufloat => (glow::RGB9_E5, glow::RGB, glow::UNSIGNED_INT_5_9_9_9_REV),
        Bc1RgbaUnorm => (glow::COMPRESSED_RGBA_S3TC_DXT1_EXT, 0, 0),
        Bc1RgbaUnormSrgb => (glow::COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT, 0, 0),
        Bc2RgbaUnorm => (0x83F2, 0, 0), // DXT3
        Bc2RgbaUnormSrgb => (0x8C4E, 0, 0),
        Bc3RgbaUnorm => (glow::COMPRESSED_RGBA_S3TC_DXT5_EXT, 0, 0),
        Bc3RgbaUnormSrgb => (glow::COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT, 0, 0),
        Bc4RUnorm => (glow::COMPRESSED_RED_RGTC1, 0, 0),
        Bc5RgUnorm => (glow::COMPRESSED_RG_RGTC2, 0, 0),
        Bc6hRgbUfloat => (glow::COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT, 0, 0),
        Bc7RgbaUnorm => (glow::COMPRESSED_RGBA_BPTC_UNORM, 0, 0),
        Bc7RgbaUnormSrgb => (glow::COMPRESSED_SRGB_ALPHA_BPTC_UNORM, 0, 0),
    }
}

pub unsafe fn upload_gpu_image(
    gl: &glow::Context,
    img: &crate::scene::texture_data::GpuImage,
) -> Result<glow::Texture, Box<dyn std::error::Error>> {
    use crate::scene::texture_data::{WRAP_MIRROR, WRAP_REPEAT};
    let filter = |linear: bool| if linear { glow::LINEAR } else { glow::NEAREST } as i32;
    let wrap = |w: u8| match w {
        WRAP_REPEAT => glow::REPEAT,
        WRAP_MIRROR => glow::MIRRORED_REPEAT,
        _ => glow::CLAMP_TO_EDGE,
    } as i32;
    let s = img.sampler;
    let n_mips = img.mips.len() as i32;
    let tex = gl.create_texture().map_err(|e| format!("tex: {e}"))?;
    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter(s.min_linear));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter(s.mag_linear));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, wrap(s.wrap_u));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, wrap(s.wrap_v));
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_BASE_LEVEL, 0);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, n_mips - 1);
    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);

    let (internal, format, ty) = gl_format(img.format);
    for (level, m) in img.mips.iter().enumerate() {
        if img.format.is_compressed() {
            gl.compressed_tex_image_2d(
                glow::TEXTURE_2D,
                level as i32,
                internal as i32,
                m.width as i32,
                m.height as i32,
                0,
                m.bytes.len() as i32,
                &m.bytes,
            );
        } else {
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                level as i32,
                internal as i32,
                m.width as i32,
                m.height as i32,
                0,
                format,
                ty,
                glow::PixelUnpackData::Slice(Some(&m.bytes)),
            );
        }
    }
    Ok(tex)
}

/// Single-mip 3D texture (tonemapping LUTs). `bytes` is x-fastest, then y, z.
pub unsafe fn upload_texture_3d(
    gl: &glow::Context,
    bytes: &[u8],
    dims: (u32, u32, u32),
    fmt: crate::scene::texture_data::TexFormat,
) -> Result<glow::Texture, Box<dyn std::error::Error>> {
    let (internal, format, ty) = gl_format(fmt);
    let tex = gl.create_texture().map_err(|e| format!("tex3d: {e}"))?;
    gl.bind_texture(glow::TEXTURE_3D, Some(tex));
    gl.tex_parameter_i32(glow::TEXTURE_3D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_3D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_3D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
    gl.tex_parameter_i32(glow::TEXTURE_3D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
    gl.tex_parameter_i32(glow::TEXTURE_3D, glow::TEXTURE_WRAP_R, glow::CLAMP_TO_EDGE as i32);
    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
    gl.tex_image_3d(
        glow::TEXTURE_3D,
        0,
        internal as i32,
        dims.0 as i32,
        dims.1 as i32,
        dims.2 as i32,
        0,
        format,
        ty,
        glow::PixelUnpackData::Slice(Some(bytes)),
    );
    Ok(tex)
}

pub unsafe fn upload_rgba_texture(
    gl: &glow::Context,
    data: &TextureData,
) -> Result<glow::Texture, Box<dyn std::error::Error>> {
    let img = crate::scene::texture_data::GpuImage::rgba8(
        data.pixels.clone(),
        data.width,
        data.height,
        data.srgb,
    );
    upload_gpu_image(gl, &img)
}

pub unsafe fn upload_texture_array(
    gl: &glow::Context,
    textures: &[TextureData],
) -> Result<glow::Texture, Box<dyn std::error::Error>> {
    const MAX: u32 = 512;
    let layers = textures.len().max(1) as i32;
    let w = textures
        .iter()
        .map(|t| t.width.min(MAX))
        .max()
        .unwrap_or(1) as i32;
    let h = textures
        .iter()
        .map(|t| t.height.min(MAX))
        .max()
        .unwrap_or(1) as i32;

    let tex = gl.create_texture().map_err(|e| format!("tex array: {e}"))?;
    gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(tex));
    gl.tex_storage_3d(glow::TEXTURE_2D_ARRAY, 1, glow::RGBA8, w, h, layers);
    gl.tex_parameter_i32(
        glow::TEXTURE_2D_ARRAY,
        glow::TEXTURE_MIN_FILTER,
        glow::LINEAR as i32,
    );
    gl.tex_parameter_i32(
        glow::TEXTURE_2D_ARRAY,
        glow::TEXTURE_MAG_FILTER,
        glow::LINEAR as i32,
    );
    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);

    for (i, t) in textures.iter().enumerate() {
        // ponytail: nearest-neighbor scale by uploading as-is if size matches; else pad/crop via stretch
        let mut pixels = t.pixels.clone();
        let tw = t.width as i32;
        let th = t.height as i32;
        if tw != w || th != h {
            // simple nearest resize to w×h
            let mut out = vec![0u8; (w * h * 4) as usize];
            for y in 0..h {
                for x in 0..w {
                    let sx = x * tw / w;
                    let sy = y * th / h;
                    let si = ((sy * tw + sx) * 4) as usize;
                    let di = ((y * w + x) * 4) as usize;
                    if si + 3 < pixels.len() {
                        out[di..di + 4].copy_from_slice(&pixels[si..si + 4]);
                    }
                }
            }
            pixels = out;
        }
        gl.tex_sub_image_3d(
            glow::TEXTURE_2D_ARRAY,
            0,
            0,
            0,
            i as i32,
            w,
            h,
            1,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(Some(&pixels)),
        );
    }
    Ok(tex)
}

pub unsafe fn create_vertex_mesh(
    gl: &glow::Context,
    mesh: &MeshData,
    with_color_attrs: bool,
) -> Result<(glow::VertexArray, glow::Buffer, glow::Buffer, i32), Box<dyn std::error::Error>> {
    let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
    let vbo = gl.create_buffer().map_err(|e| e.to_string())?;
    let ebo = gl.create_buffer().map_err(|e| e.to_string())?;
    gl.bind_vertex_array(Some(vao));
    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
    gl.buffer_data_u8_slice(
        glow::ARRAY_BUFFER,
        bytemuck::cast_slice(&mesh.vertices),
        glow::DYNAMIC_DRAW,
    );
    let stride = mem::size_of::<Vertex>() as i32;
    gl.enable_vertex_attrib_array(0);
    gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
    gl.enable_vertex_attrib_array(1);
    gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
    gl.enable_vertex_attrib_array(2);
    gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, stride, 24);
    if with_color_attrs {
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, stride, 32);
    }
    gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
    gl.buffer_data_u8_slice(
        glow::ELEMENT_ARRAY_BUFFER,
        bytemuck::cast_slice(&mesh.indices),
        glow::STATIC_DRAW,
    );
    Ok((vao, vbo, ebo, mesh.indices.len() as i32))
}

pub unsafe fn update_vbo(gl: &glow::Context, vbo: glow::Buffer, vertices: &[Vertex]) {
    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
    gl.buffer_data_u8_slice(
        glow::ARRAY_BUFFER,
        bytemuck::cast_slice(vertices),
        glow::DYNAMIC_DRAW,
    );
}

pub fn init_multi_programs(
    gl: &glow::Context,
) -> Result<HashMap<String, glow::Program>, Box<dyn std::error::Error>> {
    let mut map = HashMap::new();
    map.insert(
        "default".into(),
        load_program(gl, "shaders/opengl/mesh.vert", "shaders/opengl/mesh.frag")?,
    );
    map.insert(
        "water".into(),
        load_program(gl, "shaders/opengl/water.vert", "shaders/opengl/water.frag")?,
    );
    map.insert(
        "wall".into(),
        load_program(gl, "shaders/opengl/wall.vert", "shaders/opengl/wall.frag")?,
    );
    map.insert(
        "sky".into(),
        load_program(gl, "shaders/opengl/sky.vert", "shaders/opengl/sky.frag")?,
    );
    Ok(map)
}

pub fn new_texture_array_state(
    gl: &glow::Context,
    mesh: &TexturedMeshData,
    textures: &[TextureData],
) -> Result<TextureArrayState, Box<dyn std::error::Error>> {
    unsafe {
        let program = load_program(
            gl,
            "shaders/opengl/texture_array.vert",
            "shaders/opengl/texture_array.frag",
        )?;
        let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
        let vbo = gl.create_buffer().map_err(|e| e.to_string())?;
        let ebo = gl.create_buffer().map_err(|e| e.to_string())?;
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(
            glow::ARRAY_BUFFER,
            bytemuck::cast_slice(&mesh.vertices),
            glow::STATIC_DRAW,
        );
        let stride = mem::size_of::<crate::scene::mesh_textured::TexturedVertex>() as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, stride, 24);
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_i32(3, 1, glow::UNSIGNED_INT, stride, 32);
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
        gl.buffer_data_u8_slice(
            glow::ELEMENT_ARRAY_BUFFER,
            bytemuck::cast_slice(&mesh.indices),
            glow::STATIC_DRAW,
        );
        let texture_array = upload_texture_array(gl, textures)?;
        gl.use_program(Some(program));
        if let Some(loc) = gl.get_uniform_location(program, "u_texture") {
            gl.uniform_1_i32(Some(&loc), 0);
        }
        Ok(TextureArrayState {
            vao,
            vbo,
            ebo,
            index_count: mesh.indices.len() as i32,
            texture_array,
            program,
            view_proj: Mat4::IDENTITY,
        })
    }
}

pub fn new_skinned_state(
    gl: &glow::Context,
    mesh: &SkinnedMeshData,
    instance_positions: &[[f32; 3]],
) -> Result<SkinnedState, Box<dyn std::error::Error>> {
    unsafe {
        let program = load_program(
            gl,
            "shaders/opengl/skinned.vert",
            "shaders/opengl/mesh.frag",
        )?;
        let vao = gl.create_vertex_array().map_err(|e| e.to_string())?;
        let vbo = gl.create_buffer().map_err(|e| e.to_string())?;
        let ebo = gl.create_buffer().map_err(|e| e.to_string())?;
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(
            glow::ARRAY_BUFFER,
            bytemuck::cast_slice(&mesh.vertices),
            glow::STATIC_DRAW,
        );
        let stride = mem::size_of::<SkinnedVertex>() as i32;
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
        gl.enable_vertex_attrib_array(2);
        gl.vertex_attrib_pointer_f32(2, 2, glow::FLOAT, false, stride, 24);
        gl.enable_vertex_attrib_array(3);
        gl.vertex_attrib_pointer_f32(3, 4, glow::FLOAT, false, stride, 32);
        gl.enable_vertex_attrib_array(4);
        gl.vertex_attrib_pointer_i32(4, 4, glow::UNSIGNED_INT, stride, 48);
        gl.enable_vertex_attrib_array(5);
        gl.vertex_attrib_pointer_f32(5, 4, glow::FLOAT, false, stride, 64);

        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
        gl.buffer_data_u8_slice(
            glow::ELEMENT_ARRAY_BUFFER,
            bytemuck::cast_slice(&mesh.indices),
            glow::STATIC_DRAW,
        );

        let instance_vbo = if !instance_positions.is_empty() {
            let ibo = gl.create_buffer().map_err(|e| e.to_string())?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(ibo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(instance_positions),
                glow::STATIC_DRAW,
            );
            gl.enable_vertex_attrib_array(6);
            gl.vertex_attrib_pointer_f32(6, 3, glow::FLOAT, false, 12, 0);
            gl.vertex_attrib_divisor(6, 1);
            Some(ibo)
        } else {
            None
        };

        let mut joints = mesh.joint_matrices.clone();
        joints.resize(128, Mat4::IDENTITY);

        Ok(SkinnedState {
            vao,
            vbo,
            ebo,
            instance_vbo,
            index_count: mesh.indices.len() as i32,
            instance_count: instance_positions.len().max(1) as i32,
            program,
            joints,
            view: Mat4::IDENTITY,
            proj: Mat4::IDENTITY,
        })
    }
}

pub fn draw_texture_array(gl: &glow::Context, state: &TextureArrayState, width: u32, height: u32) {
    unsafe {
        gl.viewport(0, 0, width as i32, height as i32);
        gl.clear_color(
            CLEAR_COLOR_MAGENTA[0],
            CLEAR_COLOR_MAGENTA[1],
            CLEAR_COLOR_MAGENTA[2],
            CLEAR_COLOR_MAGENTA[3],
        );
        gl.enable(glow::DEPTH_TEST);
        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
        gl.use_program(Some(state.program));
        if let Some(loc) = gl.get_uniform_location(state.program, "u_view_proj") {
            gl.uniform_matrix_4_f32_slice(Some(&loc), false, &state.view_proj.to_cols_array());
        }
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D_ARRAY, Some(state.texture_array));
        gl.bind_vertex_array(Some(state.vao));
        gl.draw_elements(
            glow::TRIANGLES,
            state.index_count,
            glow::UNSIGNED_INT,
            0,
        );
    }
}

pub fn draw_multi(
    gl: &glow::Context,
    state: &MultiMeshState,
    width: u32,
    height: u32,
    time: f32,
    fluid_sky: bool,
) {
    unsafe {
        gl.viewport(0, 0, width as i32, height as i32);
        gl.clear_color(
            CLEAR_COLOR_MAGENTA[0],
            CLEAR_COLOR_MAGENTA[1],
            CLEAR_COLOR_MAGENTA[2],
            CLEAR_COLOR_MAGENTA[3],
        );
        gl.enable(glow::DEPTH_TEST);
        gl.depth_func(glow::LESS);
        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);

        // Fullscreen procedural sky (matches Vulkan fluid sky intent).
        if fluid_sky {
            if let Some(&sky) = state.programs.get("sky") {
                gl.depth_mask(false);
                gl.use_program(Some(sky));
                // empty VAO — vertices come from gl_VertexID
                gl.bind_vertex_array(None);
                gl.draw_arrays(glow::TRIANGLES, 0, 3);
                gl.depth_mask(true);
            }
        }

        for mesh in &state.meshes {
            if mesh.pipeline == "sky" {
                continue; // drawn as fullscreen pass
            }
            let program = state
                .programs
                .get(&mesh.pipeline)
                .or_else(|| state.programs.get("default"));
            let Some(&program) = program else { continue };
            gl.use_program(Some(program));
            if let Some(loc) = gl.get_uniform_location(program, "u_time") {
                gl.uniform_1_f32(Some(&loc), time);
            }
            if let Some(loc) = gl.get_uniform_location(program, "u_use_view_proj") {
                gl.uniform_1_i32(Some(&loc), 0);
            }
            if let Some(tex) = mesh.texture {
                gl.active_texture(glow::TEXTURE0);
                gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                if let Some(loc) = gl.get_uniform_location(program, "u_texture") {
                    gl.uniform_1_i32(Some(&loc), 0);
                }
                if let Some(loc) = gl.get_uniform_location(program, "u_has_texture") {
                    gl.uniform_1_i32(Some(&loc), 1);
                }
            } else if let Some(loc) = gl.get_uniform_location(program, "u_has_texture") {
                gl.uniform_1_i32(Some(&loc), 0);
            }
            // water uses blending
            if mesh.pipeline == "water" {
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
            } else {
                gl.disable(glow::BLEND);
            }
            gl.bind_vertex_array(Some(mesh.vao));
            gl.draw_elements(
                glow::TRIANGLES,
                mesh.index_count,
                glow::UNSIGNED_INT,
                0,
            );
        }
        gl.disable(glow::BLEND);
    }
}

pub fn draw_skinned(gl: &glow::Context, state: &SkinnedState, width: u32, height: u32) {
    unsafe {
        gl.viewport(0, 0, width as i32, height as i32);
        gl.clear_color(
            CLEAR_COLOR_MAGENTA[0],
            CLEAR_COLOR_MAGENTA[1],
            CLEAR_COLOR_MAGENTA[2],
            CLEAR_COLOR_MAGENTA[3],
        );
        gl.enable(glow::DEPTH_TEST);
        gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
        gl.use_program(Some(state.program));

        for (i, joint) in state.joints.iter().enumerate().take(128) {
            let name = format!("u_joints[{i}]");
            if let Some(loc) = gl.get_uniform_location(state.program, &name) {
                gl.uniform_matrix_4_f32_slice(Some(&loc), false, &joint.to_cols_array());
            }
        }
        if let Some(loc) = gl.get_uniform_location(state.program, "u_view") {
            gl.uniform_matrix_4_f32_slice(Some(&loc), false, &state.view.to_cols_array());
        }
        if let Some(loc) = gl.get_uniform_location(state.program, "u_proj") {
            gl.uniform_matrix_4_f32_slice(Some(&loc), false, &state.proj.to_cols_array());
        }
        if let Some(loc) = gl.get_uniform_location(state.program, "u_has_instances") {
            gl.uniform_1_i32(
                Some(&loc),
                if state.instance_vbo.is_some() { 1 } else { 0 },
            );
        }
        gl.bind_vertex_array(Some(state.vao));
        if state.instance_count > 1 {
            gl.draw_elements_instanced(
                glow::TRIANGLES,
                state.index_count,
                glow::UNSIGNED_INT,
                0,
                state.instance_count,
            );
        } else {
            gl.draw_elements(
                glow::TRIANGLES,
                state.index_count,
                glow::UNSIGNED_INT,
                0,
            );
        }
    }
}
