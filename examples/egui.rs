//! Egui overlay on both backends (Vulkan: egui-ash-renderer, OpenGL: egui_glow).

use bevy::math::{Mat4, Vec3};
use bevy::input::mouse::{MouseButton, MouseMotion, MouseWheel};
use egui_legacy as egui;

use flo::prelude::*;
use flo::{
    vulkan_renderer_unified::VulkanRenderer,
    fps_logger::FpsLogger,
    BackendKind, resolve_backend,
};

fn main() {
    App::new()
        .add_plugins(FloPlugin::default())
        .init_resource::<EguiInputState>()
        .add_systems(PostStartup, setup_renderer)
        .add_systems(Update, (collect_egui_input, render_frame).chain())
        .run();
}

struct FloContext {
    kind: BackendKind,
    vk: Option<VulkanRenderer>,
    gl: Option<FloRenderer>,
    fps_logger: FpsLogger,
    demo_text: String,
    slider_value: f32,
    checkbox_value: bool,
}

#[derive(Resource, Default)]
struct EguiInputState {
    events: Vec<egui::Event>,
    cursor_pos: Option<egui::Pos2>,
}

fn collect_egui_input(
    mut egui_input: ResMut<EguiInputState>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mouse_button_input: Res<ButtonInput<MouseButton>>,
    mut mouse_wheel_events: MessageReader<MouseWheel>,
    _keyboard_input: Res<ButtonInput<KeyCode>>,
    _mouse_motion: MessageReader<MouseMotion>,
) {
    egui_input.events.clear();
    let Ok(window) = windows.single() else {
        return;
    };
    if let Some(cursor_pos) = window.cursor_position() {
        let pos = egui::pos2(cursor_pos.x, cursor_pos.y);
        egui_input.cursor_pos = Some(pos);
        egui_input.events.push(egui::Event::PointerMoved(pos));
    }
    if let Some(cursor_pos) = egui_input.cursor_pos {
        for (btn, egui_btn) in [
            (MouseButton::Left, egui::PointerButton::Primary),
            (MouseButton::Right, egui::PointerButton::Secondary),
        ] {
            if mouse_button_input.just_pressed(btn) {
                egui_input.events.push(egui::Event::PointerButton {
                    pos: cursor_pos,
                    button: egui_btn,
                    pressed: true,
                    modifiers: egui::Modifiers::default(),
                });
            }
            if mouse_button_input.just_released(btn) {
                egui_input.events.push(egui::Event::PointerButton {
                    pos: cursor_pos,
                    button: egui_btn,
                    pressed: false,
                    modifiers: egui::Modifiers::default(),
                });
            }
        }
    }
    for event in mouse_wheel_events.read() {
        egui_input.events.push(egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: egui::vec2(event.x, event.y),
            modifiers: egui::Modifiers::default(),
        });
    }
}

fn setup_renderer(world: &mut World) {
    let backend = world.resource::<FloConfig>().backend;
    let kind = resolve_backend(backend).expect("backend");
    let (handle, width, height) = {
        let mut q =
            world.query_filtered::<(&RawHandleWrapperHolder, &Window), With<PrimaryWindow>>();
        let (h, w) = q.single(world).expect("window");
        (
            h.clone(),
            w.physical_width().max(1),
            w.physical_height().max(1),
        )
    };

    let ctx = match kind {
        BackendKind::Vulkan => {
            let mut renderer = VulkanRenderer::new_simple(
                &handle,
                "shaders/triangle.vert.spv",
                "shaders/triangle.frag.spv",
                3,
            )
            .expect("vk triangle");
            let rp = renderer.get_render_pass();
            renderer.initialize_egui(rp).expect("egui init");
            FloContext {
                kind,
                vk: Some(renderer),
                gl: None,
                fps_logger: FpsLogger::new(),
                demo_text: "Hello from egui!".into(),
                slider_value: 0.5,
                checkbox_value: true,
            }
        }
        BackendKind::OpenGl => {
            let mut renderer = FloRenderer::new_simple_with_size(
                BackendPreference::OpenGl,
                &handle,
                "shaders/triangle.vert.spv",
                "shaders/triangle.frag.spv",
                3,
                width,
                height,
            )
            .expect("gl triangle");
            renderer
                .initialize_egui_gl()
                .expect("egui_glow init");
            FloContext {
                kind,
                vk: None,
                gl: Some(renderer),
                fps_logger: FpsLogger::new(),
                demo_text: "Hello from egui (OpenGL)!".into(),
                slider_value: 0.5,
                checkbox_value: true,
            }
        }
    };
    world.insert_non_send(ctx);
}

fn run_ui(
    ctx: &egui::Context,
    raw_input: egui::RawInput,
    demo_text: &mut String,
    slider_value: &mut f32,
    checkbox_value: &mut bool,
    frame_time_ms: f32,
    backend_label: &str,
) -> egui::FullOutput {
    ctx.begin_pass(raw_input);
    egui::Window::new("Egui Demo")
        .default_pos(egui::pos2(50.0, 50.0))
        .show(ctx, |ui| {
            ui.heading(format!("{backend_label} + Egui"));
            ui.separator();
            ui.label("Immediate-mode UI over Flo renderer");
            ui.horizontal(|ui| {
                ui.label("Text:");
                ui.text_edit_singleline(demo_text);
            });
            ui.add(egui::Slider::new(slider_value, 0.0..=1.0).text("Slider"));
            ui.checkbox(checkbox_value, "Checkbox");
            if ui.button("Click me!").clicked() {
                *demo_text = "Button was clicked!".into();
            }
            ui.separator();
            ui.label(format!("Frame: {frame_time_ms:.2}ms"));
        });
    egui::Window::new("Settings")
        .default_pos(egui::pos2(300.0, 50.0))
        .show(ctx, |ui| {
            ui.heading("Settings");
            if ui.button("Reset").clicked() {
                *slider_value = 0.5;
                *checkbox_value = true;
                *demo_text = format!("Hello from egui ({backend_label})!");
            }
        });
    ctx.end_pass()
}

fn render_frame(
    mut flo: NonSendMut<FloContext>,
    time: Res<Time>,
    windows: Query<&Window, With<PrimaryWindow>>,
    egui_input: Res<EguiInputState>,
) {
    flo.fps_logger.update(&time);
    let Ok(window) = windows.single() else {
        return;
    };
    let width = window.width();
    let height = window.height();
    let frame_time_ms = time.delta_secs() * 1000.0;

    let mut demo_text = flo.demo_text.clone();
    let mut slider_value = flo.slider_value;
    let mut checkbox_value = flo.checkbox_value;

    match flo.kind {
        BackendKind::OpenGl => {
            let output = {
                let Some(ref mut renderer) = flo.gl else {
                    return;
                };
                let Some(ctx) = renderer.get_egui_context_gl() else {
                    renderer.render_frame();
                    return;
                };
                let mut raw_input = egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, height),
                    )),
                    time: Some(time.elapsed_secs_f64()),
                    predicted_dt: time.delta_secs(),
                    ..Default::default()
                };
                raw_input.events = egui_input.events.clone();
                Some(run_ui(
                    ctx,
                    raw_input,
                    &mut demo_text,
                    &mut slider_value,
                    &mut checkbox_value,
                    frame_time_ms,
                    "OpenGL",
                ))
            };
            flo.demo_text = demo_text;
            flo.slider_value = slider_value;
            flo.checkbox_value = checkbox_value;
            if let Some(ref mut renderer) = flo.gl {
                renderer.render_frame_with_egui_gl(output);
            }
        }
        BackendKind::Vulkan => {
            let egui_output = {
                let Some(ref mut renderer) = flo.vk else {
                    return;
                };
                if let Some(ctx) = renderer.get_egui_context() {
                    let mut raw_input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(width, height),
                        )),
                        time: Some(time.elapsed_secs_f64()),
                        predicted_dt: time.delta_secs(),
                        ..Default::default()
                    };
                    raw_input.events = egui_input.events.clone();
                    Some(run_ui(
                        ctx,
                        raw_input,
                        &mut demo_text,
                        &mut slider_value,
                        &mut checkbox_value,
                        frame_time_ms,
                        "Vulkan",
                    ))
                } else {
                    None
                }
            };
            flo.demo_text = demo_text;
            flo.slider_value = slider_value;
            flo.checkbox_value = checkbox_value;

            let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
            let proj = Mat4::perspective_rh(45.0_f32.to_radians(), width / height.max(0.001), 0.1, 100.0);
            if let Some(ref mut renderer) = flo.vk {
                renderer.render_frame_with_egui(view, proj, egui_output);
            }
        }
    }
}
