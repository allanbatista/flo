# Exemplos Vulkan legados

## Responsabilidade

Executam o renderer Vulkan dentro de uma aplicação Bevy e exercitam janela, glTF, animação, fluido e UI.

## Entidades

- `triangle`, `cube` e `wireframe_cube`: geometria Vulkan básica.
- `grapes` e `grapes_1000`: glTF texturizado e instanciamento.
- `fluid_sim`: simulação de fluido.
- `aula`: cena glTF com câmera controlada.
- `mannequin_animation`: cena glTF animada e skinning.
- `egui`: UI `egui_legacy` compatível com `egui-ash-renderer`.

## Relações

- Todos dependem de `setup_bevy_app` ou registram os plugins Bevy equivalentes.
- `aula` usa `Transform::to_matrix` para gerar a matriz de visão.
- `mannequin_animation` registra `WorldSerializationPlugin` e usa `WorldAssetRoot` para carregar a cena glTF.
- `egui` usa `MessageReader` para mensagens de mouse e `egui_legacy` para o contexto do renderer Vulkan.

## Fluxo

A aplicação cria a janela Bevy, obtém `RawHandleWrapperHolder`, inicializa `VulkanRenderer` e renderiza a cada frame. Os exemplos de glTF aguardam o asset antes de criar ou alimentar o renderer.

## Fontes no codigo

- `examples/triangle.rs`
- `examples/cube.rs`
- `examples/wireframe_cube.rs`
- `examples/grapes.rs`
- `examples/grapes_1000.rs`
- `examples/fluid_sim.rs`
- `examples/aula.rs`
- `examples/mannequin_animation.rs`
- `examples/egui.rs`
