//! CPU-side texture bytes (backend-agnostic).

#[derive(Clone)]
pub struct TextureData {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Base-color / emissive → true (sRGB). MR / normal / AO → false (linear).
    pub srgb: bool,
}

impl TextureData {
    pub fn new(pixels: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            pixels,
            width,
            height,
            srgb: true,
        }
    }

    pub fn new_linear(pixels: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            pixels,
            width,
            height,
            srgb: false,
        }
    }

    pub fn placeholder() -> Self {
        let pixels = vec![
            128, 0, 128, 255, 255, 0, 255, 255, 255, 0, 255, 255, 128, 0, 128, 255,
        ];
        Self {
            pixels,
            width: 2,
            height: 2,
            srgb: true,
        }
    }
}
