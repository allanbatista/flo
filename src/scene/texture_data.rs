//! CPU-side texture bytes (backend-agnostic).

#[derive(Clone)]
pub struct TextureData {
    pub pixels: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

impl TextureData {
    pub fn new(pixels: Vec<u8>, width: u32, height: u32) -> Self {
        Self {
            pixels,
            width,
            height,
        }
    }

    pub fn placeholder() -> Self {
        // 2x2 purple/magenta checker
        let pixels = vec![
            128, 0, 128, 255, 255, 0, 255, 255, 255, 0, 255, 255, 128, 0, 128, 255,
        ];
        Self {
            pixels,
            width: 2,
            height: 2,
        }
    }
}
