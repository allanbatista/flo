//! OpenGL backend (glow) — populated in later phases.
//!
//! Enabled with feature `opengl`.

#[cfg(feature = "opengl")]
pub mod stub {
    // ponytail: real context/renderer land in phase 2
}

/// Placeholder until OpenGL renderer exists.
#[derive(Debug)]
pub struct OpenGlRenderer;

impl OpenGlRenderer {
    pub fn render_frame(&mut self) {
        // unreachable until phase 2
    }
}
