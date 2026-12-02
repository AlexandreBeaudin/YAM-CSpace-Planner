"""Headless, CPU-rendered views of the simulated YAM workcell."""

import numpy as np
from PIL import Image, ImageDraw


SIZE = (640, 480)
IMAGE_CENTER = (np.asarray(SIZE) - 1) / 2
NEAR = .025
LIGHTS = np.array([[-.4, .45, .8], [.32, -.86, .4]])
LIGHTS /= np.linalg.norm(LIGHTS, axis=1, keepdims=True)
BOX_FACES = np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4],
                      [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])
BOX_TRIANGLES = BOX_FACES[:, [[0, 2, 1], [0, 3, 2]]].reshape(-1, 3)


def look_at(eye, target, up):
    forward = np.asarray(target) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return np.asarray(eye), np.column_stack((right, np.cross(forward, right), forward))


def image_point(point, camera, focal):
    eye, axes = camera
    x, y, z = (np.asarray(point) - eye) @ axes
    return focal * np.array([x, y]) / z + IMAGE_CENTER if z > NEAR else None


def box_vertices(center, half_size, rotation):
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1
    return (corners * half_size) @ rotation.T + center


def clip_polygon(vertices):
    """Clip a polygon in camera coordinates against the near plane."""
    clipped = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        a_visible, b_visible = a[2] >= NEAR, b[2] >= NEAR
        if a_visible:
            clipped.append(a)
        if a_visible != b_visible:
            clipped.append(a + (NEAR - a[2]) / (b[2] - a[2]) * (b - a))
    return np.asarray(clipped)


def reduce_mesh(vertices, faces):
    # Weld nearby vertices to keep the original silhouettes at replay resolution.
    _, groups = np.unique(np.floor(vertices / .0025).astype(int), axis=0, return_inverse=True)
    points = np.zeros((groups.max() + 1, 3))
    np.add.at(points, groups, vertices)
    points /= np.bincount(groups)[:, None]
    faces = groups[faces]
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[valid]
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    return points[faces[unique]]


class WorkcellRenderer:
    def __init__(self, planner, center, table_z, goal, block_size, *, fixture=None):
        self.planner = planner
        self.center, self.table_z, self.goal, self.block_size = center, table_z, goal, block_size
        self.fixture_triangles = None
        if fixture is not None:
            self.fixture_triangles = box_vertices(*fixture, np.eye(3))[BOX_TRIANGLES]
        self.main_focal = 710.
        self.main = look_at(np.r_[center + [.23, -.16], table_z + .79],
                            np.r_[center + [.045, 0.], table_z + .025], [1., 0., 0.])
        self.spectator = look_at(np.r_[center + [.40, -.65], table_z + .34],
                                 np.r_[center + [-.045, 0.], table_z + .185], [0., 0., 1.])
        self.meshes = []
        model = planner.model
        silver_shells = {'link1', 'link2', 'link3'}
        for geom, mesh in enumerate(model.geom_dataid):
            vertex_start, face_start = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vertices = model.mesh_vert[vertex_start:vertex_start + model.mesh_vertnum[mesh]]
            faces = model.mesh_face[face_start:face_start + model.mesh_facenum[mesh]]
            name = model.mesh(mesh).name
            color = (179, 191, 200) if name in silver_shells else (52, 61, 70)
            self.meshes.append((geom, reduce_mesh(vertices, faces), color))
        sky = np.linspace([127, 145, 148], [93, 107, 112], SIZE[1]).astype(np.uint8)
        self.background = Image.fromarray(np.broadcast_to(sky[:, None, :], (SIZE[1], SIZE[0], 3)).copy())
        self.static_backgrounds = {}

    def camera(self, view, position, rotation):
        if view == 'main':
            return self.main, self.main_focal
        if view == 'spectator':
            return self.spectator, 670.
        eye = position + rotation @ [.080, 0., -.13]
        return look_at(eye, position + rotation[:, 2] * .016, rotation[:, 0]), 510.

    def tabletop(self, camera, focal):
        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        eye, axes = camera
        z = self.table_z
        x0, x1 = -.06, self.center[0] + .29
        y0, y1 = self.center[1] - .29, self.center[1] + .29

        def projected(points):
            clipped = clip_polygon((np.asarray(points) - eye) @ axes)
            if len(clipped) == 0:
                return []
            return [tuple(pixel) for pixel in focal * clipped[:, :2] / clipped[:, 2:] + IMAGE_CENTER]

        def polygon(points, color):
            pixels = projected(points)
            if len(pixels) >= 3:
                draw.polygon(pixels, fill=color)

        def line(a, b, color, width=1):
            pixels = projected([a, b])
            if len(pixels) >= 2:
                draw.line(pixels[:2], fill=color, width=width)

        polygon([(x0, y0, z-.034), (x0, y1, z-.034), (x0, y1, z), (x0, y0, z)], '#a1abb0')
        polygon([(x0, y0, z-.034), (x1, y0, z-.034), (x1, y0, z), (x0, y0, z)], '#77848a')
        polygon([(x1, y0, z-.034), (x1, y1, z-.034), (x1, y1, z), (x1, y0, z)], '#77848a')
        polygon([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], '#30383f')
        for x in np.arange(x0 + .02, x1, .037):
            line((x, y0, z), (x, y1, z), '#69757d')
        for y in np.arange(y0 + .02, y1, .042):
            line((x0, y, z), (x1, y, z), '#69757d')
        polygon([(-.049, y0, z+.003), (.021, y0, z+.003), (.021, y1, z+.003), (-.049, y1, z+.003)], '#9aa7ae')
        for x in (-.043, -.024, .010, .017):
            line((x, y0, z+.004), (x, y1, z+.004), '#5a686f')
        x, y, _ = self.goal
        paper = [(x+dx, y+dy, z+.001) for dx, dy in [(-.049, -.049), (.049, -.049), (.049, .049), (-.049, .049)]]
        polygon(paper, '#e8e8df')
        for sign in (-1, 1):
            line((x-.029, y-.029*sign, z+.002), (x+.029, y+.029*sign, z+.002), '#181c22', 4)
        return image

    def render(self, view, q, block, block_rotation, held):
        model, data = self.planner.model, self.planner.data
        rendered_q = q.copy()
        if held:
            rendered_q[6] = max(rendered_q[6], self.block_size / .095)
        position, rotation = self.planner.fk(rendered_q)
        camera, focal = self.camera(view, position, rotation)
        if view == 'left':
            image = self.tabletop(camera, focal)
        else:
            if view not in self.static_backgrounds:
                self.static_backgrounds[view] = self.tabletop(camera, focal)
            image = self.static_backgrounds[view].copy()
        draw = ImageDraw.Draw(image)
        shadow = ImageDraw.Draw(image, 'RGBA')
        elevation = max(0., block[2] - self.table_z - self.block_size / 2)
        angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        for radius, opacity in ((.046, 22), (.038, 34), (.030, 45)):
            points = [image_point([block[0] + radius * np.cos(angle) + elevation * .24,
                                   block[1] + radius * np.sin(angle) - elevation * .25,
                                   self.table_z + .002], camera, focal) for angle in angles]
            if all(point is not None for point in points):
                shadow.polygon([tuple(point) for point in points], fill=(13, 18, 22, opacity))
        surfaces, colors = [], []
        for geom, triangles, color in self.meshes:
            world = triangles @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            surfaces.append(world)
            colors.append(np.broadcast_to(color, (len(world), 3)))
        cube = box_vertices(block, self.block_size / 2, block_rotation)
        surfaces.append(cube[BOX_TRIANGLES])
        colors.append(np.broadcast_to((244, 115, 151), (len(BOX_TRIANGLES), 3)))
        if self.fixture_triangles is not None:
            surfaces.append(self.fixture_triangles)
            colors.append(np.broadcast_to((237, 182, 80), (len(BOX_TRIANGLES), 3)))
        self.draw_surfaces(draw, np.concatenate(surfaces), np.concatenate(colors), camera, focal)
        return image

    @staticmethod
    def draw_surfaces(draw, triangles, colors, camera, focal):
        eye, axes = camera
        camera_triangles = (triangles - eye) @ axes
        keep = np.any(camera_triangles[:, :, 2] >= NEAR, axis=1)
        triangles, camera_triangles, colors = triangles[keep], camera_triangles[keep], colors[keep]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        keep = np.einsum('ij,ij->i', normals, triangles[:, 0] - eye) < 0
        normals, camera_triangles, colors = normals[keep], camera_triangles[keep], colors[keep]
        depths = camera_triangles[:, :, 2]
        shade = .50 + np.maximum(normals @ LIGHTS.T, 0.) @ [.44, .22]
        colors = np.round(np.clip(colors * shade[:, None], 0, 255)).astype(np.uint8).tolist()
        projected = (focal * camera_triangles[:, :, :2] / np.maximum(depths[:, :, None], NEAR) + IMAGE_CENTER).tolist()
        clipped = np.any(depths < NEAR, axis=1)
        for index in np.argsort(-depths.mean(axis=1)):
            if clipped[index]:
                cut = clip_polygon(camera_triangles[index])
                points = focal * cut[:, :2] / cut[:, 2:] + IMAGE_CENTER
            else:
                points = projected[index]
            draw.polygon([tuple(point) for point in points], fill=tuple(colors[index]))
