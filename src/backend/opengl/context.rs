//! OpenGL context on an existing Bevy/winit window (glutin + glow).

use std::ffi::CString;
use std::num::NonZeroU32;
use std::sync::Arc;

use glow::HasContext;
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{
    ContextApi, ContextAttributesBuilder, NotCurrentGlContext, PossiblyCurrentContext,
    PossiblyCurrentGlContext, Version,
};
use glutin::display::{Display, DisplayApiPreference};
use glutin::prelude::*;
use glutin::surface::{Surface, SurfaceAttributesBuilder, SwapInterval, WindowSurface};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle};

pub struct GlContext {
    /// Shared so `egui_glow::Painter` can hold the same context.
    pub gl: Arc<glow::Context>,
    surface: Surface<WindowSurface>,
    context: PossiblyCurrentContext,
    /// Keep the GL display alive for the process lifetime of this context.
    _display: Display,
}

// Bevy resources require Send; GL is main-thread only in practice.
// ponytail: unsafe Send/Sync — never use Flo OpenGL systems off the main thread.
unsafe impl Send for GlContext {}
unsafe impl Sync for GlContext {}

impl GlContext {
    pub unsafe fn new(
        display_handle: RawDisplayHandle,
        window_handle: RawWindowHandle,
        width: u32,
        height: u32,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let preference = display_preference(window_handle);
        let gl_display = Display::new(display_handle, preference)
            .map_err(|e| format!("glutin Display::new: {e}"))?;

        let template = ConfigTemplateBuilder::new()
            .with_alpha_size(8)
            .with_depth_size(24)
            .compatible_with_native_window(window_handle)
            .build();

        let config = gl_display
            .find_configs(template)
            .map_err(|e| format!("find_configs: {e}"))?
            .next()
            .ok_or("no matching GL config for window")?;

        let context_attributes = ContextAttributesBuilder::new()
            .with_context_api(ContextApi::OpenGl(Some(Version::new(3, 3))))
            .build(Some(window_handle));

        let not_current = gl_display
            .create_context(&config, &context_attributes)
            .map_err(|e| format!("create_context: {e}"))?;

        let w = NonZeroU32::new(width.max(1)).unwrap();
        let h = NonZeroU32::new(height.max(1)).unwrap();
        let surface_attributes =
            SurfaceAttributesBuilder::<WindowSurface>::new().build(window_handle, w, h);

        let surface = gl_display
            .create_window_surface(&config, &surface_attributes)
            .map_err(|e| format!("create_window_surface: {e}"))?;

        let context = not_current
            .make_current(&surface)
            .map_err(|e| format!("make_current: {e}"))?;

        // Uncapped present (MAILBOX-like intent); ignore if the driver rejects it.
        let _ = surface.set_swap_interval(&context, SwapInterval::DontWait);

        let gl = Arc::new(glow::Context::from_loader_function(|s| {
            let c = CString::new(s).ok();
            c.map(|c| gl_display.get_proc_address(&c) as *const _)
                .unwrap_or(std::ptr::null())
        }));

        // Match Vulkan swapchain B8G8R8A8_SRGB: fragment writes linear, GPU encodes sRGB.
        // Without this, tonemap output is written as raw bytes and looks washed vs Vulkan.
        unsafe {
            gl.enable(glow::FRAMEBUFFER_SRGB);
        }

        println!(
            "flo opengl: {} (FRAMEBUFFER_SRGB on)",
            gl.get_parameter_string(glow::VERSION)
        );

        Ok(Self {
            gl,
            surface,
            context,
            _display: gl_display,
        })
    }

    pub fn gl_arc(&self) -> Arc<glow::Context> {
        Arc::clone(&self.gl)
    }

    /// Swap interval: 1 = vsync (cap to refresh), 0 = uncapped.
    pub fn set_vsync(&self, vsync: bool) {
        let interval = if vsync {
            SwapInterval::Wait(std::num::NonZeroU32::new(1).unwrap())
        } else {
            SwapInterval::DontWait
        };
        let _ = self.surface.set_swap_interval(&self.context, interval);
    }

    pub fn make_current(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.context.is_current() {
            return Ok(());
        }
        self.context
            .make_current(&self.surface)
            .map_err(|e| format!("make_current: {e}").into())
    }

    pub fn swap_buffers(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.surface
            .swap_buffers(&self.context)
            .map_err(|e| format!("swap_buffers: {e}").into())
    }

    #[allow(dead_code)]
    pub fn resize(&self, width: u32, height: u32) {
        if let (Some(w), Some(h)) = (NonZeroU32::new(width.max(1)), NonZeroU32::new(height.max(1)))
        {
            self.surface.resize(&self.context, w, h);
        }
    }
}

fn display_preference(window_handle: RawWindowHandle) -> DisplayApiPreference {
    // EGL attaches cleanly to an existing Bevy window (no GLX visual match required).
    #[cfg(target_os = "linux")]
    {
        let _ = window_handle;
        return DisplayApiPreference::Egl;
    }
    #[cfg(target_os = "windows")]
    {
        return DisplayApiPreference::Wgl(Some(window_handle));
    }
    #[cfg(target_os = "macos")]
    {
        let _ = window_handle;
        return DisplayApiPreference::Cgl;
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        let _ = window_handle;
        DisplayApiPreference::Egl
    }
}
