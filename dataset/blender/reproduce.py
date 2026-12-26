"""Recreate three examples from the paper in Blender, and check mask geometry.

Run in a separate instance.
blender -b --factory-startup --disable-autoexec -t 3 --python-exit-code 1 --python reproduce.py -- output
The output directory must be new or empty. No downloads or model required.
"""
from pathlib import Path
import math
import csv
import json
import sys
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'generator'))
from worlds import scene as original_scene

W, H = 256, 144
tree_cache = {}
materials = {}


def coord(v):
    return Vector((v[0], -v[2], v[1]))


def material(color):
    key = tuple(float(n) for n in color)
    if key not in materials:
        rgb = tuple(np.rint(np.array(color)**(1/2.2)*255).astype(int))
        mat = bpy.data.materials.new('RGB %02X%02X%02X' % rgb)
        if bpy.app.version < (5,0,0):
            mat.use_nodes = True
        mat.diffuse_color = (*key, 1)
        shader = mat.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = (*key, 1)
        shader.inputs['Roughness'].default_value = .64
        materials[key] = mat
    return materials[key]


def make_mesh(stage, name, geometry):
    raw = geometry.array().reshape(-1, 3, 9)
    tri = raw[:, :, :3].copy()
    a, b = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    # The original rasterizer has no back-face culling.
    flip = np.sum(np.cross(a, b)*raw[:, 0, 3:6], axis=1) < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    tri = tri[:, :, [0, 2, 1]]
    tri[:, :, 1] *= -1
    vertices, ids = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    palette, color_ids = np.unique(raw[:, 0, 6:], axis=0, return_inverse=True)
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices.tolist(), [], faces.tolist())
    data.update()
    assert len(data.polygons) == len(color_ids)
    for color in palette:
        data.materials.append(material(color))
    data.polygons.foreach_set('material_index', color_ids.astype('int32').reshape(-1))
    obj = bpy.data.objects.new(name, data)
    stage.collection.objects.link(obj)
    tree_cache[obj.name] = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(),
                                               all_triangles=True, epsilon=0.)
    return obj


def camera(stage, name):
    c = bpy.data.cameras.new(name)
    c.sensor_fit = 'HORIZONTAL'
    c.sensor_width = 36.
    cam = bpy.data.objects.new(name, c)
    stage.collection.objects.link(cam)
    return cam


def look(obj, target):
    obj.rotation_euler = (Vector(target)-obj.location).to_track_quat('-Z','Y').to_euler()


def build(sid, spec):
    meshes, params = original_scene(spec['scene'], spec['attempt'])
    for key in ('seed','setting','kinds'):
        assert params[key] == spec[key]
    # Camera parameters are checked against the archive before conversion to Blender.
    assert json.loads(json.dumps(params['trajectory'])) == spec['trajectory']
    stage = bpy.data.scenes.new(sid+' '+spec['setting'].split('-')[0])
    bpy.context.window.scene = stage
    stage.frame_start, stage.frame_end = 1, 33
    stage.render.fps = 12
    stage.render.resolution_percentage = 100
    stage.render.resolution_x = W
    stage.render.resolution_y = H
    stage.render.engine = 'CYCLES'
    stage.cycles.device = 'CPU'
    stage.cycles.samples = 8
    stage.cycles.max_bounces = 3
    stage.cycles.use_denoising = True
    stage.view_settings.view_transform = 'Standard'
    stage.view_settings.exposure = -.28
    stage.world = bpy.data.worlds.new(sid+' sky')
    if bpy.app.version < (5,0,0):
        stage.world.use_nodes = True
    sky = stage.world.node_tree.nodes.get('Background')
    sky.inputs['Color'].default_value = (.78,.87,1.,1.)
    sky.inputs['Strength'].default_value = .82
    light = bpy.data.lights.new(sid+' sun', 'SUN')
    light.energy, light.angle = 2.45, .11
    light.color = tuple(min(1.,t) for t in params['tint'])
    sun = bpy.data.objects.new(light.name, light)
    stage.collection.objects.link(sun)
    sun.location = coord(params['sun'])*10
    look(sun, (0,0,0))
    labels = ['World', 'A '+spec['kinds'][0], 'B '+spec['kinds'][1]]
    objs = [make_mesh(stage, sid+' '+n, m) for n,m in zip(labels,meshes)]
    cam = camera(stage, sid+' input')
    cam.data.lens = 18 * spec['trajectory'][0][0][2]
    stage.camera = cam
    for frame,((eye, target, zoom), poses) in enumerate(spec['trajectory'],1):
        assert zoom == spec['trajectory'][0][0][2]
        cam.location = coord(eye)
        look(cam, coord(target))
        cam.keyframe_insert('location',frame=frame)
        cam.keyframe_insert('rotation_euler',frame=frame)
        for obj,(move,turn) in zip(objs,poses):
            obj.location = coord(move)
            obj.rotation_euler.z = math.pi if turn < 0 else 0
            if obj != objs[0]:
                obj.keyframe_insert('location',frame=frame)
    stage.frame_set(spec['frame'])
    overview = camera(stage, sid+' overview')
    overview.data.type = 'ORTHO'
    overview.data.ortho_scale = {'s2698':12.6,'s2525':10.,'s2513':13.1}[sid]
    center = (objs[1].location+objs[2].location)*.5
    center.z = .78
    overview.location = center + Vector((4.,-7.,11.3))
    look(overview, center)
    stage.timeline_markers.new('Paper',frame=spec['frame'])
    stage.render.filepath = '//'+sid+'_'
    return stage, cam, objs, overview


def masks(stage, cam, objs):
    # The original renderer reads the lower-right sample of a 2 by 2 pixel grid.
    # This corresponds to x+0.75, y+0.75 from the upper left in the saved image.
    active = bpy.context.evaluated_depsgraph_get()
    active.update()
    pose = cam.matrix_world
    corners = cam.data.view_frame(scene=stage)
    TL = pose.to_3x3() @ corners[3]
    TR = pose.to_3x3() @ corners[0]
    BL = pose.to_3x3() @ corners[2]
    dx = (TR-TL)/W
    dy = (BL-TL)/H
    rays = []
    for obj in objs:
        inv = obj.matrix_world.inverted()
        axes = inv.to_3x3()
        start = inv @ pose.translation
        rays.append((tree_cache[obj.name].ray_cast, start, axes))
    raw = np.full((3,H,W), np.inf)
    for j in range(H):
        start = TL+(j+.75)*dy+.75*dx
        for i in range(W):
            ray = start+i*dx
            for k,(cast,origin,rot) in enumerate(rays):
                hit = cast(origin,rot @ ray)[3]
                if hit is not None:
                    raw[k,j,i] = hit
    mask = raw.argmin(0).astype('uint8')
    opening = ((mask==1)&(raw[2]<raw[0])).astype('uint8')
    opening += 2*((mask==2)&(raw[1]<raw[0])).astype('uint8')
    return mask, opening

def validate(stage, cam, objs, sid, spec, ref, rows, just_one):
    base = ref[sid+'_mask']
    hidden = ref[sid+'_opened']
    for j in ([spec['frame']] if just_one else range(1,34)):
        stage.frame_set(j)
        actual, revealed = masks(stage, cam, objs)
        goal, gt = base[j-1], hidden[j-1]
        a, b = revealed==1, gt==1
        rows.append([sid, j, int((actual != goal).sum()), int((revealed != gt).sum()),
                     int((a&b).sum()), int((a|b).sum()), int(a.sum()), int(b.sum())])
    stage.frame_set(spec['frame'])
    print('Geometry', sid, rows[-1], flush=True)


def illustrate(stage, cam, overview, sid, out):
    stage.camera = overview
    stage.render.resolution_x = 864
    stage.render.resolution_y = 500
    stage.render.image_settings.file_format = 'PNG'
    stage.render.filepath = str(out/(sid+'_overview.png'))
    bpy.ops.render.render(write_still=True,scene=stage.name)
    if '--frames' in sys.argv:
        current = stage.frame_current
        zoom = overview.data.ortho_scale
        overview.data.ortho_scale = {'s2698':17.2,'s2525':13.,'s2513':17.8}[sid]
        stage.render.resolution_x,stage.render.resolution_y = 576,324
        stage.cycles.samples = 5
        stage.render.use_persistent_data = True
        stage.render.filepath = str(out/(sid+'_frame_'))
        bpy.ops.render.render(animation=True,scene=stage.name)
        stage.render.use_persistent_data = False
        stage.frame_set(current)
        overview.data.ortho_scale = zoom
        stage.cycles.samples = 8
    stage.camera = cam
    stage.render.resolution_x, stage.render.resolution_y = W,H
    stage.render.filepath = '//'+sid+'_'


def portable_paths():
    # Blender may keep fixed-length path buffers in the file after a shorter
    # pathname replaces a longer one. Clear unused bytes before sharing.
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'FILE_BROWSER' and space.params:
                    space.params.directory = b'/' * 1023
                    space.params.directory = b'//'
    for scene in bpy.data.scenes:
        saved = scene.render.filepath
        if not saved.startswith('//'):
            raise ValueError('Expected a relative render path')
        scene.render.filepath = '/' * 1023
        scene.render.filepath = saved


def main():
    if not bpy.app.background or '--factory-startup' not in sys.argv:
        raise RuntimeError('Run in an isolated background Blender with --factory-startup.')
    argv = sys.argv[sys.argv.index('--')+1:]
    out = Path(argv[0]).resolve()
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise RuntimeError('Use an empty output directory.')
    specs = json.loads((HERE/'scenes.json').read_text(encoding='utf-8-sig'))
    rows = []
    first = bpy.context.scene
    stages = []
    with np.load(HERE/'masks.npz',allow_pickle=False) as ref:
        for sid,spec in specs.items():
            stage, cam, objs, overview = build(sid,spec)
            stages.append(stage)
            if '--no-test' not in argv:
                validate(stage,cam,objs,sid,spec,ref,rows,'--quick' in argv)
            if '--no-render' not in argv:
                illustrate(stage,cam,overview,sid,out)
    if rows:
        with (out/'blender_check.csv').open('w',encoding='utf-8',newline='') as h:
            writer = csv.writer(h,lineterminator='\n')
            writer.writerow(['scene','frame','mask_differences','opened_differences',
                             'intersection','union','blender_hidden','archive_hidden'])
            writer.writerows(rows)
        sums = np.array([x[2:] for x in rows]).sum(0)
        print('CHECKS',len(rows),sums,'IOU',sums[2]/max(sums[3],1),flush=True)
    bpy.context.window.scene = stages[0]
    bpy.data.scenes.remove(first)
    bpy.data.orphans_purge(do_recursive=True)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                view = area.spaces.active
                view.region_3d.view_perspective = 'CAMERA'
                view.shading.type = 'SOLID'
                view.shading.color_type = 'MATERIAL'
                view.overlay.show_overlays = False
    if '--no-file' not in argv:
        portable_paths()
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(out/'paired_scenes.blend'),compress=True)
    print('FINISHED',flush=True)


if __name__ == '__main__':
    main()
