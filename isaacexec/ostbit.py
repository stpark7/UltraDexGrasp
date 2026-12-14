"""OSTBIT 104.705.09 geometry, in metres, with the long side along world X."""
import math


OUTER_HALF_XY = (0.200, 0.150)
INNER_HALF_XY = (0.185, 0.138)
FLOOR_HEIGHT = 0.006
RIM_HEIGHT = 0.020
RELEASE_GAP = 0.008
ASSET_FILES = ('ostbit.usdc', 'ostbit_basecolor.jpg', 'ostbit_metallic_roughness.jpg')


def collision_boxes(center_xy=(0., 0.), table_height=0.):
    """Same solid floor and four low rim colliders for USD and cuRobo."""
    x, y = center_xy
    outer_x, outer_y = OUTER_HALF_XY
    inner_x, inner_y = INNER_HALF_XY
    rim_z = table_height + (FLOOR_HEIGHT + RIM_HEIGHT) / 2
    rim_h = RIM_HEIGHT - FLOOR_HEIGHT
    return {
        'floor': ((x, y, table_height + FLOOR_HEIGHT / 2), (2 * outer_x, 2 * outer_y, FLOOR_HEIGHT)),
        'rim_x_min': ((x - (outer_x + inner_x) / 2, y, rim_z), (outer_x - inner_x, 2 * outer_y, rim_h)),
        'rim_x_max': ((x + (outer_x + inner_x) / 2, y, rim_z), (outer_x - inner_x, 2 * outer_y, rim_h)),
        'rim_y_min': ((x, y - (outer_y + inner_y) / 2, rim_z), (2 * inner_x, outer_y - inner_y, rim_h)),
        'rim_y_max': ((x, y + (outer_y + inner_y) / 2, rim_z), (2 * inner_x, outer_y - inner_y, rim_h)),
    }


def load_obj_vertices(path):
    with open(path, encoding='utf-8') as stream:
        return [tuple(map(float, fields[1:4])) for line in stream
                if (fields := line.split()) and fields[0] == 'v']


def rotation_rows(quat):
    length = math.hypot(*quat)
    w, x, y, z = (v / length for v in quat)
    return ((1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)),
            (2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)),
            (2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)))


def mesh_bounds(vertices, quat, scale):
    """XYZ extents relative to the placed origin, including asymmetric handles and rims."""
    bounds = []
    for a, b, c in rotation_rows(quat):
        coordinates = [a*x + b*y + c*z for x, y, z in vertices]
        bounds.append((min(coordinates) * scale, max(coordinates) * scale))
    return bounds


def target_region(center_xy, bounds):
    """Erode the usable floor by the footprint and reserve up to 15 mm per edge."""
    region = []
    for center, half, (lo, hi) in zip(center_xy, INNER_HALF_XY, bounds):
        start, stop = center - half - lo, center + half - hi
        if stop <= start:
            raise ValueError('object footprint does not fit the OSTBIT tray')
        margin = min(.015, (stop - start) / 4)
        region.append((start + margin, stop - margin))
    return region
