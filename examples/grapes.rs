use flo::prelude::*;
use flo::fps_logger::FpsLogger;
use flo::gltf_loader::GltfData;

fn main() {
    App::new()
        .add_plugins(FloPlugin::default())
        .add_systems(PostStartup, setup_renderer)
        .add_systems(Update, render_frame)
        .run();
}

struct FloContext {
    renderer: FloRenderer,
    fps_logger: FpsLogger,
}

fn setup_renderer(world: &mut World) {
    let backend = world.resource::<FloConfig>().backend;

    let (handle, width, height) = {
        let mut q =
            world.query_filtered::<(&RawHandleWrapperHolder, &Window), With<PrimaryWindow>>();
        let (handle_wrapper, window) = q.single(world).expect("primary window");
        println!("Window size: {:?}x{:?}", window.width(), window.height());
        (
            handle_wrapper.clone(),
            window.physical_width().max(1),
            window.physical_height().max(1),
        )
    };

    let gltf_data =
        GltfData::load_from_file("assets/red_grapes_wjbgdiz_low.glb").expect("load GLB");
    let texture = gltf_data
        .texture_data
        .expect("grape GLB has no texture");

    let renderer = FloRenderer::new_textured(
        backend,
        &handle,
        &gltf_data.mesh_data,
        &texture,
        width,
        height,
        true, // CCW (matches previous grapes example)
    )
    .expect("create Flo textured renderer");

    world.insert_non_send(FloContext {
        renderer,
        fps_logger: FpsLogger::new(),
    });
}

fn render_frame(mut ctx: NonSendMut<FloContext>, time: Res<Time>) {
    ctx.fps_logger.update(&time);
    ctx.renderer.render_frame();
}
