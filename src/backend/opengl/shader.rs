//! Compile GLSL source into a linked program (glow).

use glow::HasContext;

pub unsafe fn compile_program(
    gl: &glow::Context,
    vert_src: &str,
    frag_src: &str,
) -> Result<glow::Program, String> {
    let program = gl.create_program().map_err(|e| e.to_string())?;

    let vs = compile_shader(gl, glow::VERTEX_SHADER, vert_src)?;
    let fs = compile_shader(gl, glow::FRAGMENT_SHADER, frag_src)?;

    gl.attach_shader(program, vs);
    gl.attach_shader(program, fs);
    gl.link_program(program);

    if !gl.get_program_link_status(program) {
        let log = gl.get_program_info_log(program);
        gl.delete_program(program);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        return Err(format!("program link failed: {log}"));
    }

    gl.detach_shader(program, vs);
    gl.detach_shader(program, fs);
    gl.delete_shader(vs);
    gl.delete_shader(fs);

    Ok(program)
}

unsafe fn compile_shader(
    gl: &glow::Context,
    kind: u32,
    src: &str,
) -> Result<glow::Shader, String> {
    let shader = gl.create_shader(kind).map_err(|e| e.to_string())?;
    gl.shader_source(shader, src);
    gl.compile_shader(shader);
    if !gl.get_shader_compile_status(shader) {
        let log = gl.get_shader_info_log(shader);
        gl.delete_shader(shader);
        return Err(format!("shader compile failed: {log}\n--- source ---\n{src}"));
    }
    Ok(shader)
}

pub fn load_shader_source(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    let src = std::fs::read_to_string(path)
        .map_err(|e| format!("read shader '{path}': {e}"))?;
    expand_includes(&src, "shaders")
}

/// Includes shipped inside the crate so host apps need no shader files on disk.
fn embedded_include(name: &str) -> Option<&'static str> {
    match name {
        "common/scene_frame.glsl" => {
            Some(include_str!("../../../shaders/common/scene_frame.glsl"))
        }
        "common/pbr_lighting.glsl" => {
            Some(include_str!("../../../shaders/common/pbr_lighting.glsl"))
        }
        "common/tonemap.glsl" => Some(include_str!("../../../shaders/common/tonemap.glsl")),
        _ => None,
    }
}

/// Expand `#include` using only compile-time embedded sources (no filesystem).
pub fn expand_embedded(src: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#include") {
            let name = rest
                .trim()
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .ok_or_else(|| format!("bad #include: {line}"))?;
            let inc = embedded_include(name)
                .ok_or_else(|| format!("no embedded include '{name}'"))?;
            out.push_str(&expand_embedded(inc)?);
            if !out.ends_with('\n') {
                out.push('\n');
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}

/// Resolve `#include "rel"` from `include_root` (OpenGL has no GL_GOOGLE_include_directive).
fn expand_includes(src: &str, include_root: &str) -> Result<String, Box<dyn std::error::Error>> {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("#include") {
            let rest = rest.trim();
            let name = rest
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .ok_or_else(|| format!("bad #include: {line}"))?;
            let inc_path = format!("{include_root}/{name}");
            let inc = std::fs::read_to_string(&inc_path)
                .map_err(|e| format!("include '{inc_path}': {e}"))?;
            let expanded = expand_includes(&inc, include_root)?;
            out.push_str(&expanded);
            if !expanded.ends_with('\n') {
                out.push('\n');
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    Ok(out)
}
