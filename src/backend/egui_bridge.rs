//! Bridge bevy_egui output (egui 0.35) to flo's painters (egui 0.32:
//! egui-ash-renderer on Vulkan, egui_glow on OpenGL).
//!
//! The paint data (meshes, texture deltas) is version-agnostic; only the Rust
//! types differ, so this is a field-by-field conversion.

use egui_legacy as le;

/// Converted egui frame ready for the legacy painters.
pub struct EguiPaint {
    pub primitives: Vec<le::ClippedPrimitive>,
    pub delta: le::TexturesDelta,
    pub pixels_per_point: f32,
}

impl EguiPaint {
    pub fn is_empty(&self) -> bool {
        self.primitives.is_empty() && self.delta.is_empty()
    }
}

pub fn convert(
    paint_jobs: &[egui::ClippedPrimitive],
    delta: &egui::TexturesDelta,
    pixels_per_point: f32,
) -> EguiPaint {
    EguiPaint {
        primitives: paint_jobs.iter().filter_map(primitive).collect(),
        delta: le::TexturesDelta {
            set: delta
                .set
                .iter()
                .map(|(id, d)| (tex_id(*id), image_delta(d)))
                .collect(),
            free: delta.free.iter().map(|id| tex_id(*id)).collect(),
        },
        pixels_per_point,
    }
}

fn primitive(p: &egui::ClippedPrimitive) -> Option<le::ClippedPrimitive> {
    let egui::epaint::Primitive::Mesh(m) = &p.primitive else {
        // Paint callbacks target a specific wgpu/glow backend; not portable.
        return None;
    };
    Some(le::ClippedPrimitive {
        clip_rect: rect(p.clip_rect),
        primitive: le::epaint::Primitive::Mesh(le::epaint::Mesh {
            indices: m.indices.clone(),
            vertices: m.vertices.iter().map(vertex).collect(),
            texture_id: tex_id(m.texture_id),
        }),
    })
}

fn vertex(v: &egui::epaint::Vertex) -> le::epaint::Vertex {
    le::epaint::Vertex {
        pos: le::pos2(v.pos.x, v.pos.y),
        uv: le::pos2(v.uv.x, v.uv.y),
        color: color(v.color),
    }
}

fn color(c: egui::Color32) -> le::Color32 {
    let [r, g, b, a] = c.to_array();
    le::Color32::from_rgba_premultiplied(r, g, b, a)
}

fn rect(r: egui::Rect) -> le::Rect {
    le::Rect::from_min_max(le::pos2(r.min.x, r.min.y), le::pos2(r.max.x, r.max.y))
}

fn tex_id(id: egui::TextureId) -> le::TextureId {
    match id {
        egui::TextureId::Managed(v) => le::TextureId::Managed(v),
        egui::TextureId::User(v) => le::TextureId::User(v),
    }
}

fn image_delta(d: &egui::epaint::ImageDelta) -> le::epaint::ImageDelta {
    let egui::epaint::image::ImageData::Color(img) = &d.image;
    le::epaint::ImageDelta {
        image: le::epaint::image::ImageData::Color(std::sync::Arc::new(
            le::ColorImage {
                size: img.size,
                source_size: le::vec2(img.source_size.x, img.source_size.y),
                pixels: img.pixels.iter().map(|c| color(*c)).collect(),
            },
        )),
        options: le::TextureOptions {
            magnification: filter(d.options.magnification),
            minification: filter(d.options.minification),
            wrap_mode: wrap(d.options.wrap_mode),
            mipmap_mode: d.options.mipmap_mode.map(filter),
        },
        pos: d.pos,
    }
}

fn filter(f: egui::TextureFilter) -> le::TextureFilter {
    match f {
        egui::TextureFilter::Nearest => le::TextureFilter::Nearest,
        egui::TextureFilter::Linear => le::TextureFilter::Linear,
    }
}

fn wrap(w: egui::TextureWrapMode) -> le::TextureWrapMode {
    match w {
        egui::TextureWrapMode::ClampToEdge => le::TextureWrapMode::ClampToEdge,
        egui::TextureWrapMode::Repeat => le::TextureWrapMode::Repeat,
        egui::TextureWrapMode::MirroredRepeat => le::TextureWrapMode::MirroredRepeat,
    }
}
