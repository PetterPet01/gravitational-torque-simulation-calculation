# run as: blender --background --python bake_blender.py
import bpy, os

OBJ_DIR   = "/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility/partseg/4500/objs"
BAKED_DIR = "/home/pet/Projects/VinRobotics/Survey_CenterOfGravity_3_29_2026/PhysX_mobility/partseg/4500/baked"
os.makedirs(BAKED_DIR, exist_ok=True)

for obj_name in ["new-0", "new-1", "new-2"]:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Import OBJ with its MTL (loads all 52 materials automatically)
    bpy.ops.wm.obj_import(filepath=f"{OBJ_DIR}/{obj_name}.obj")
    obj = bpy.context.selected_objects[0]

    # Smart UV unwrap
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(angle_limit=66, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Create a new 2048×2048 bake target image
    bake_img = bpy.data.images.new(f"{obj_name}_baked", width=2048, height=2048)

    # Assign bake target to all material slots
    for mat_slot in obj.material_slots:
        mat  = mat_slot.material
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        tex_node = nodes.new("ShaderNodeTexImage")
        tex_node.image = bake_img
        # Make it active (Blender bakes to the active image node)
        nodes.active = tex_node

    # Bake diffuse color from all 52 view textures onto the new UV layout
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.samples = 1
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"})

    # Save
    bake_img.filepath_raw = f"{BAKED_DIR}/{obj_name}_atlas.png"
    bake_img.file_format  = "PNG"
    bake_img.save()
    print(f"Baked: {obj_name}")