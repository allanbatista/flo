//! OpenGL renderer covering simple, textured, multi-mesh, skinned, texture-array.

use std::mem;
use std::sync::Arc;
use std::time::Instant;

use bevy::math::Mat4;
use bevy::window::RawHandleWrapperHolder;
use egui_legacy as egui;
use glow::HasContext;

use crate::scene::mesh::{MeshData, Vertex};
use crate::scene::mesh_textured::TexturedMeshData;
use crate::scene::skinned_mesh::SkinnedMeshData;
use crate::scene::texture_data::TextureData;
use crate::util::constants::CLEAR_COLOR_MAGENTA;

use super::advanced::{
    create_context, create_vertex_mesh, draw_multi, draw_skinned, draw_texture_array,
    init_multi_programs, load_program, new_skinned_state, new_texture_array_state, update_vbo,
    upload_rgba_texture, GlGpuMesh, MultiMeshState, SkinnedState, TextureArrayState,
};
use super::context::GlContext;

enum DrawKind {
    Simple { vertex_count: u32 },
    Mesh {
        index_count: i32,
        instance_count: i32,
        vbo: glow::Buffer,
        ebo: glow::Buffer,
        instance_vbo: Option<glow::Buffer>,
        texture: Option<glow::Texture>,
        use_view_proj: bool,
        view_proj: Mat4,
        colored: bool,
    },
    TextureArray(TextureArrayState),
    Multi(MultiMeshState),
    Skinned(SkinnedState),
}

struct EguiGl {
    ctx: egui::Context,
    painter: egui_glow::Painter,
}

pub struct OpenGlRenderer {
    ctx: GlContext,
    program: Option<glow::Program>,
    vao: Option<glow::VertexArray>,
    kind: DrawKind,
    start_time: Instant,
    width: u32,
    height: u32,
    has_depth: bool,
    clear_color: [f32; 4],
    fluid_mode: bool,
    egui: Option<EguiGl>,
}

unsafe impl Send for OpenGlRenderer {}
unsafe impl Sync for OpenGlRenderer {}

impl OpenGlRenderer {
    pub fn new_simple(
        window_handle: &RawHandleWrapperHolder,
        vert_shader_path: &str,
        frag_shader_path: &str,
        vertex_count: u32,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let program = load_program(&ctx.gl, vert_shader_path, frag_shader_path)?;
        let vao = unsafe {
            ctx.gl
                .create_vertex_array()
                .map_err(|e| format!("vao: {e}"))?
        };
        let has_depth = vertex_count >= 36;
        let clear_color = [0.0, 0.0, 0.0, 1.0];
        unsafe {
            let gl = &ctx.gl;
            gl.bind_vertex_array(Some(vao));
            gl.use_program(Some(program));
            gl.viewport(0, 0, width.max(1) as i32, height.max(1) as i32);
            gl.clear_color(0.0, 0.0, 0.0, 1.0);
            if has_depth {
                gl.enable(glow::DEPTH_TEST);
            }
            gl.disable(glow::CULL_FACE);
        }
        Ok(Self {
            ctx,
            program: Some(program),
            vao: Some(vao),
            kind: DrawKind::Simple { vertex_count },
            start_time: Instant::now(),
            width: width.max(1),
            height: height.max(1),
            has_depth,
            clear_color,
            fluid_mode: false,
            egui: None,
        })
    }

    pub fn new_from_mesh_data(
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let program = load_program(
            &ctx.gl,
            "shaders/opengl/mesh.vert",
            "shaders/opengl/mesh.frag",
        )?;
        let (vao, vbo, ebo, index_count) =
            unsafe { create_vertex_mesh(&ctx.gl, mesh, true)? };
        unsafe {
            ctx.gl.enable(glow::DEPTH_TEST);
            ctx.gl.disable(glow::CULL_FACE);
        }
        Ok(Self {
            ctx,
            program: Some(program),
            vao: Some(vao),
            kind: DrawKind::Mesh {
                index_count,
                instance_count: 1,
                vbo,
                ebo,
                instance_vbo: None,
                texture: None,
                use_view_proj: false,
                view_proj: Mat4::IDENTITY,
                colored: true,
            },
            start_time: Instant::now(),
            width: width.max(1),
            height: height.max(1),
            has_depth: true,
            clear_color: CLEAR_COLOR_MAGENTA,
            fluid_mode: false,
            egui: None,
        })
    }

    pub fn new_textured(
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        texture: &TextureData,
        width: u32,
        height: u32,
        front_ccw: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::new_textured_inner(window_handle, mesh, Some(texture), &[], width, height, front_ccw, false)
    }

    pub fn new_textured_instanced(
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        texture: Option<&TextureData>,
        instance_positions: &[[f32; 3]],
        width: u32,
        height: u32,
        front_ccw: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if texture.is_none() {
            return Err("OpenGL instanced path requires texture".into());
        }
        Self::new_textured_inner(
            window_handle,
            mesh,
            texture,
            instance_positions,
            width,
            height,
            front_ccw,
            true,
        )
    }

    fn new_textured_inner(
        window_handle: &RawHandleWrapperHolder,
        mesh: &MeshData,
        texture: Option<&TextureData>,
        instance_positions: &[[f32; 3]],
        width: u32,
        height: u32,
        front_ccw: bool,
        instanced_shaders: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let (vert, frag) = if instanced_shaders {
            (
                "shaders/opengl/mesh_textured_instanced.vert",
                "shaders/opengl/mesh_textured.frag",
            )
        } else {
            (
                "shaders/opengl/mesh_textured.vert",
                "shaders/opengl/mesh_textured.frag",
            )
        };
        let program = load_program(&ctx.gl, vert, frag)?;
        let (vao, vbo, ebo, index_count) =
            unsafe { create_vertex_mesh(&ctx.gl, mesh, false)? };

        let instance_vbo = unsafe {
            let gl = &ctx.gl;
            gl.bind_vertex_array(Some(vao));
            if !instance_positions.is_empty() {
                let ibo = gl.create_buffer().map_err(|e| e.to_string())?;
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(ibo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(instance_positions),
                    glow::STATIC_DRAW,
                );
                gl.enable_vertex_attrib_array(3);
                gl.vertex_attrib_pointer_f32(3, 3, glow::FLOAT, false, 12, 0);
                gl.vertex_attrib_divisor(3, 1);
                Some(ibo)
            } else {
                None
            }
        };

        let texture_id = unsafe {
            if let Some(t) = texture {
                Some(upload_rgba_texture(&ctx.gl, t)?)
            } else {
                None
            }
        };

        unsafe {
            let gl = &ctx.gl;
            gl.use_program(Some(program));
            if let Some(loc) = gl.get_uniform_location(program, "u_texture") {
                gl.uniform_1_i32(Some(&loc), 0);
            }
            gl.enable(glow::DEPTH_TEST);
            gl.enable(glow::CULL_FACE);
            gl.cull_face(glow::BACK);
            gl.front_face(if front_ccw { glow::CCW } else { glow::CW });
        }

        Ok(Self {
            ctx,
            program: Some(program),
            vao: Some(vao),
            kind: DrawKind::Mesh {
                index_count,
                instance_count: instance_positions.len().max(1) as i32,
                vbo,
                ebo,
                instance_vbo,
                texture: texture_id,
                use_view_proj: false,
                view_proj: Mat4::IDENTITY,
                colored: false,
            },
            start_time: Instant::now(),
            width: width.max(1),
            height: height.max(1),
            has_depth: true,
            clear_color: CLEAR_COLOR_MAGENTA,
            fluid_mode: false,
            egui: None,
        })
    }

    pub fn new_texture_array(
        window_handle: &RawHandleWrapperHolder,
        mesh: &TexturedMeshData,
        textures: &[TextureData],
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let state = new_texture_array_state(&ctx.gl, mesh, textures)?;
        unsafe {
            ctx.gl.enable(glow::DEPTH_TEST);
            ctx.gl.enable(glow::CULL_FACE);
        }
        Ok(Self {
            ctx,
            program: None,
            vao: None,
            kind: DrawKind::TextureArray(state),
            start_time: Instant::now(),
            width: width.max(1),
            height: height.max(1),
            has_depth: true,
            clear_color: CLEAR_COLOR_MAGENTA,
            fluid_mode: false,
            egui: None,
        })
    }

    pub fn new_multi_base(
        window_handle: &RawHandleWrapperHolder,
        _mesh: &MeshData,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let programs = init_multi_programs(&ctx.gl)?;
        // Start empty — callers add water/wall meshes explicitly (no placeholder draw).
        let meshes = Vec::new();
        unsafe {
            ctx.gl.enable(glow::DEPTH_TEST);
        }
        Ok(Self {
            ctx,
            program: None,
            vao: None,
            kind: DrawKind::Multi(MultiMeshState { meshes, programs }),
            start_time: Instant::now(),
            width: width.max(1),
            height: height.max(1),
            has_depth: true,
            clear_color: CLEAR_COLOR_MAGENTA,
            fluid_mode: true,
            egui: None,
        })
    }

    pub fn add_mesh(&mut self, mesh: &MeshData) -> Result<usize, Box<dyn std::error::Error>> {
        let DrawKind::Multi(state) = &mut self.kind else {
            return Err("add_mesh only on multi renderer".into());
        };
        let (vao, vbo, ebo, index_count) =
            unsafe { create_vertex_mesh(&self.ctx.gl, mesh, true)? };
        let idx = state.meshes.len();
        state.meshes.push(GlGpuMesh {
            vao,
            vbo,
            ebo,
            index_count,
            pipeline: "default".into(),
            texture: None,
            transform: Mat4::IDENTITY,
        });
        Ok(idx)
    }

    pub fn set_mesh_pipeline(&mut self, mesh_index: usize, name: &str) {
        if let DrawKind::Multi(state) = &mut self.kind {
            if let Some(m) = state.meshes.get_mut(mesh_index) {
                m.pipeline = name.to_string();
            }
        }
    }

    pub fn update_mesh_transforms(&mut self, mesh_index: usize, transforms: Vec<Mat4>) {
        if let DrawKind::Multi(state) = &mut self.kind {
            if let Some(m) = state.meshes.get_mut(mesh_index) {
                if let Some(t) = transforms.first() {
                    m.transform = *t;
                }
            }
        }
    }

    pub fn update_mesh_vertices_full(&mut self, mesh_index: usize, vertices: &[Vertex]) {
        if let DrawKind::Multi(state) = &mut self.kind {
            if let Some(m) = state.meshes.get(mesh_index) {
                unsafe { update_vbo(&self.ctx.gl, m.vbo, vertices) };
            }
        }
    }

    pub fn set_mesh_texture(&mut self, mesh_index: usize, texture: &TextureData) -> Result<(), Box<dyn std::error::Error>> {
        let DrawKind::Multi(state) = &mut self.kind else {
            return Err("not multi".into());
        };
        let tex = unsafe { upload_rgba_texture(&self.ctx.gl, texture)? };
        if let Some(m) = state.meshes.get_mut(mesh_index) {
            m.texture = Some(tex);
        }
        Ok(())
    }

    /// no-op pipeline register for API parity with Vulkan fluid helpers
    pub fn add_named_pipeline(&mut self, name: &str, vert: &str, frag: &str) -> Result<(), Box<dyn std::error::Error>> {
        if let DrawKind::Multi(state) = &mut self.kind {
            let program = load_program(&self.ctx.gl, vert, frag)?;
            state.programs.insert(name.to_string(), program);
        }
        Ok(())
    }

    pub fn new_skinned(
        window_handle: &RawHandleWrapperHolder,
        mesh: &SkinnedMeshData,
        instance_positions: &[[f32; 3]],
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let ctx = create_context(window_handle, width, height)?;
        let state = new_skinned_state(&ctx.gl, mesh, instance_positions)?;
        unsafe {
            ctx.gl.enable(glow::DEPTH_TEST);
            ctx.gl.disable(glow::CULL_FACE);
        }
        Ok(Self {
            ctx,
            program: None,
            vao: None,
            kind: DrawKind::Skinned(state),
            start_time: Instant::now(),
            width: width.max(1),
            height: height.max(1),
            has_depth: true,
            clear_color: CLEAR_COLOR_MAGENTA,
            fluid_mode: false,
            egui: None,
        })
    }

    pub fn update_skinned_joints(&mut self, joints: &[Mat4]) {
        if let DrawKind::Skinned(state) = &mut self.kind {
            for (i, j) in joints.iter().enumerate().take(128) {
                if i < state.joints.len() {
                    state.joints[i] = *j;
                }
            }
        }
    }

    pub fn set_skinned_camera(&mut self, view: Mat4, proj: Mat4) {
        if let DrawKind::Skinned(state) = &mut self.kind {
            state.view = view;
            state.proj = proj;
        }
    }

    pub fn set_view_proj(&mut self, view_proj: Mat4) {
        match &mut self.kind {
            DrawKind::TextureArray(s) => s.view_proj = view_proj,
            DrawKind::Mesh { use_view_proj, view_proj: vp, .. } => {
                *use_view_proj = true;
                *vp = view_proj;
            }
            _ => {}
        }
    }

    pub fn render_frame(&mut self) {
        self.draw(false);
    }

    pub fn render_frame_instanced(&mut self) {
        self.draw(true);
    }

    pub fn render_frame_with_view_proj(&mut self, view_proj: Mat4) {
        self.set_view_proj(view_proj);
        self.draw(false);
    }

    pub fn render_frame_fluid(&mut self) {
        self.fluid_mode = true;
        self.draw(false);
    }

    pub fn render_frame_with_camera_multi(&mut self, view: Mat4, proj: Mat4) {
        self.set_skinned_camera(view, proj);
        self.draw(false);
    }

    pub fn initialize_egui(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let _ = self.ctx.make_current();
        let gl = self.ctx.gl_arc();
        let painter = egui_glow::Painter::new(gl, "", None, false)
            .map_err(|e| format!("egui_glow painter: {e}"))?;
        self.egui = Some(EguiGl {
            ctx: egui::Context::default(),
            painter,
        });
        Ok(())
    }

    pub fn get_egui_context(&mut self) -> Option<&egui::Context> {
        self.egui.as_ref().map(|e| &e.ctx)
    }

    /// Draw 3D frame then paint egui overlay (OpenGL).
    pub fn render_frame_with_egui(&mut self, egui_output: Option<egui::FullOutput>) {
        self.draw_inner(false, false);
        if let (Some(egui_gl), Some(output)) = (self.egui.as_mut(), egui_output) {
            let _ = self.ctx.make_current();
            let pixels_per_point = output.pixels_per_point;
            let clipped = egui_gl.ctx.tessellate(output.shapes, pixels_per_point);
            egui_gl.painter.paint_and_update_textures(
                [self.width, self.height],
                pixels_per_point,
                &clipped,
                &output.textures_delta,
            );
        }
        if let Err(e) = self.ctx.swap_buffers() {
            eprintln!("flo opengl swap: {e}");
        }
    }

    fn draw(&mut self, force_instanced: bool) {
        self.draw_inner(force_instanced, true);
    }

    fn draw_inner(&mut self, force_instanced: bool, do_swap: bool) {
        if let Err(e) = self.ctx.make_current() {
            eprintln!("flo opengl make_current: {e}");
            return;
        }
        let time = self.start_time.elapsed().as_secs_f32();
        let w = self.width;
        let h = self.height;
        let fluid = self.fluid_mode;

        match &self.kind {
            DrawKind::TextureArray(state) => {
                draw_texture_array(&self.ctx.gl, state, w, h);
            }
            DrawKind::Multi(state) => {
                draw_multi(&self.ctx.gl, state, w, h, time, fluid);
            }
            DrawKind::Skinned(state) => {
                draw_skinned(&self.ctx.gl, state, w, h);
            }
            DrawKind::Simple { vertex_count } => unsafe {
                let gl = &self.ctx.gl;
                gl.viewport(0, 0, w as i32, h as i32);
                gl.clear_color(0.0, 0.0, 0.0, 1.0);
                if self.has_depth {
                    gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
                } else {
                    gl.clear(glow::COLOR_BUFFER_BIT);
                }
                if let Some(p) = self.program {
                    gl.use_program(Some(p));
                    if let Some(loc) = gl.get_uniform_location(p, "u_time") {
                        gl.uniform_1_f32(Some(&loc), time);
                    }
                }
                if let Some(vao) = self.vao {
                    gl.bind_vertex_array(Some(vao));
                }
                gl.draw_arrays(glow::TRIANGLES, 0, *vertex_count as i32);
            },
            DrawKind::Mesh {
                index_count,
                instance_count,
                texture,
                use_view_proj,
                view_proj,
                ..
            } => unsafe {
                let gl = &self.ctx.gl;
                gl.viewport(0, 0, w as i32, h as i32);
                gl.clear_color(
                    self.clear_color[0],
                    self.clear_color[1],
                    self.clear_color[2],
                    self.clear_color[3],
                );
                gl.clear(glow::COLOR_BUFFER_BIT | glow::DEPTH_BUFFER_BIT);
                if let Some(p) = self.program {
                    gl.use_program(Some(p));
                    if let Some(loc) = gl.get_uniform_location(p, "u_time") {
                        gl.uniform_1_f32(Some(&loc), time);
                    }
                    if let Some(loc) = gl.get_uniform_location(p, "u_use_view_proj") {
                        gl.uniform_1_i32(Some(&loc), if *use_view_proj { 1 } else { 0 });
                    }
                    if let Some(loc) = gl.get_uniform_location(p, "u_view_proj") {
                        gl.uniform_matrix_4_f32_slice(
                            Some(&loc),
                            false,
                            &view_proj.to_cols_array(),
                        );
                    }
                }
                if let Some(tex) = texture {
                    gl.active_texture(glow::TEXTURE0);
                    gl.bind_texture(glow::TEXTURE_2D, Some(*tex));
                }
                if let Some(vao) = self.vao {
                    gl.bind_vertex_array(Some(vao));
                }
                let instanced = force_instanced || *instance_count > 1;
                if instanced {
                    gl.draw_elements_instanced(
                        glow::TRIANGLES,
                        *index_count,
                        glow::UNSIGNED_INT,
                        0,
                        *instance_count,
                    );
                } else {
                    gl.draw_elements(glow::TRIANGLES, *index_count, glow::UNSIGNED_INT, 0);
                }
            },
        }

        if do_swap {
            if let Err(e) = self.ctx.swap_buffers() {
                eprintln!("flo opengl swap: {e}");
            }
        }
    }

    /// Shared glow context for `egui_glow` (keep OpenGlRenderer alive).
    pub fn glow_context(&self) -> &glow::Context {
        &self.ctx.gl
    }

    pub fn glow_arc(&self) -> Arc<glow::Context> {
        self.ctx.gl_arc()
    }
}

impl Drop for OpenGlRenderer {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        if let Some(mut egui) = self.egui.take() {
            egui.painter.destroy();
        }
        unsafe {
            let gl = &self.ctx.gl;
            match &self.kind {
                DrawKind::Mesh {
                    vbo,
                    ebo,
                    instance_vbo,
                    texture,
                    ..
                } => {
                    gl.delete_buffer(*vbo);
                    gl.delete_buffer(*ebo);
                    if let Some(b) = instance_vbo {
                        gl.delete_buffer(*b);
                    }
                    if let Some(t) = texture {
                        gl.delete_texture(*t);
                    }
                }
                DrawKind::TextureArray(s) => {
                    gl.delete_buffer(s.vbo);
                    gl.delete_buffer(s.ebo);
                    gl.delete_texture(s.texture_array);
                    gl.delete_vertex_array(s.vao);
                    gl.delete_program(s.program);
                }
                DrawKind::Multi(s) => {
                    for m in &s.meshes {
                        gl.delete_buffer(m.vbo);
                        gl.delete_buffer(m.ebo);
                        gl.delete_vertex_array(m.vao);
                        if let Some(t) = m.texture {
                            gl.delete_texture(t);
                        }
                    }
                    for p in s.programs.values() {
                        gl.delete_program(*p);
                    }
                }
                DrawKind::Skinned(s) => {
                    gl.delete_buffer(s.vbo);
                    gl.delete_buffer(s.ebo);
                    if let Some(b) = s.instance_vbo {
                        gl.delete_buffer(b);
                    }
                    gl.delete_vertex_array(s.vao);
                    gl.delete_program(s.program);
                }
                DrawKind::Simple { .. } => {}
            }
            if let Some(vao) = self.vao {
                gl.delete_vertex_array(vao);
            }
            if let Some(p) = self.program {
                gl.delete_program(p);
            }
        }
    }
}

// silence unused import if compile_program only used via load_program
#[allow(unused_imports)]
use super::shader::compile_program as _;
#[allow(unused_imports)]
use mem as _;
