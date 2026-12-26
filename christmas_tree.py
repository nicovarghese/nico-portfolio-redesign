"""Rotating, point-cloud ASCII Christmas tree. Requires pygame and numpy."""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import numpy as np
import pygame


# ---------------------------------------------------------------------------
# Display and render settings
# ---------------------------------------------------------------------------
COLS, ROWS = 88, 74
CELL_W, CELL_H = 9, 14
WIDTH, HEIGHT = COLS * CELL_W, ROWS * CELL_H
FPS = 30
LOOP_SECONDS = 16.0
FONT_SIZE = 15
CAMERA_DISTANCE = 7.4
FOCAL_LENGTH = 930.0
SCREEN_CX = WIDTH * 0.5
SCREEN_CY = HEIGHT * 0.49
BACKGROUND = (11, 13, 16)

# Each color has four pre-rendered light levels. The glyph surface itself is
# an atlas entry: every printable ASCII code from 32 through 126 is prepared.
PALETTE = np.array([
    (25, 56, 36),    # 0: dark inner core
    (46, 139, 87),   # 1: pine green
    (60, 179, 113),  # 2: bright needles
    (139, 90, 43),   # 3: bark
    (92, 58, 33),    # 4: dark bark
    (225, 235, 236), # 5: snow
    (255, 215, 0),   # 6: gold
    (255, 236, 139), # 7: pale gold
    (230, 57, 70),   # 8: crimson
    (255, 209, 102), # 9: bauble gold
    (224, 225, 221), # 10: silver
    (255, 246, 221), # 11: warm white light
    (255, 155, 63),  # 12: amber light
    (255, 76, 91),   # 13: red light
    (80, 220, 255),  # 14: cyan light
    (117, 255, 150), # 15: green light
    (174, 47, 59),   # 16: red gift
    (42, 111, 72),   # 17: green gift
    (49, 99, 169),   # 18: blue gift
    (196, 149, 52),  # 19: gold gift
    (236, 197, 95),  # 20: ribbon gold
    (224, 225, 221), # 21: ribbon silver
    (243, 78, 83),   # 22: ribbon red
    (255, 248, 203), # 23: star
    (130, 151, 169), # 24: dim snow
], dtype=np.uint8)
LIGHT_LEVELS = (0.42, 0.61, 0.80, 1.0)
RAMP = " .,:-=+*#%@"


# Cloud arrays are stored in world coordinates. Stage and grow fields let the
# renderer reveal the pieces in sequence without rebuilding the point cloud.
class CloudBuilder:
    def __init__(self) -> None:
        self.points: list[tuple[float, float, float]] = []
        self.normals: list[tuple[float, float, float]] = []
        self.materials: list[int] = []
        self.stages: list[float] = []
        self.growth: list[float] = []

    def add(self, p, n, material: int, stage: float, growth: float = 0.0) -> None:
        self.points.append((float(p[0]), float(p[1]), float(p[2])))
        self.normals.append((float(n[0]), float(n[1]), float(n[2])))
        self.materials.append(material)
        self.stages.append(stage)
        self.growth.append(growth)

    def arrays(self):
        return (
            np.asarray(self.points, dtype=np.float32),
            np.asarray(self.normals, dtype=np.float32),
            np.asarray(self.materials, dtype=np.int16),
            np.asarray(self.stages, dtype=np.float32),
            np.asarray(self.growth, dtype=np.float32),
        )


def smoothstep(a: float, b: float, value: float) -> float:
    if b <= a:
        return 1.0 if value >= b else 0.0
    q = max(0.0, min(1.0, (value - a) / (b - a)))
    return q * q * (3.0 - 2.0 * q)


def tree_radius(height: float) -> float:
    """A slightly irregular, tiered cone envelope from base to apex."""
    h = max(0.0, min(1.0, height))
    return 1.22 * (1.0 - h) ** 0.84 * (0.93 + 0.07 * math.sin(h * math.pi * 24.0))


def build_scene():
    b = CloudBuilder()
    rng = random.Random(20261116)

    # 24 branch whorls; each branch droops as it extends outward. Dense needle
    # points plus a dark inner cone keep the silhouette full while it rotates.
    for _ in range(1250):
        h = rng.random() * 0.94
        theta = rng.random() * math.tau
        r = tree_radius(h) * math.sqrt(rng.random()) * 0.72
        y = -1.78 + h * 3.48
        x, z = math.cos(theta) * r, math.sin(theta) * r
        n = (math.cos(theta), 0.22, math.sin(theta))
        b.add((x, y, z), n, 0, 0.0, h)

    for tier in range(24):
        h = 0.04 + tier * (0.92 / 23.0)
        y0 = -1.78 + h * 3.48
        radius = tree_radius(h)
        branches = 13 if tier < 17 else 10
        for branch in range(branches):
            theta = (branch + (tier % 2) * 0.48) * math.tau / branches
            length = radius * rng.uniform(0.78, 1.08)
            count = 26 if tier < 16 else 21
            for j in range(count):
                along = j / (count - 1)
                # Branch core, needles, and scattered outer tips.
                radial = 0.035 + length * along
                sideways = rng.gauss(0.0, 0.036 + along * 0.018)
                rr = radial + sideways
                droop = 0.15 * along * along + rng.uniform(-0.025, 0.025)
                x = math.cos(theta) * rr
                z = math.sin(theta) * rr
                y = y0 - droop + rng.uniform(-0.018, 0.018)
                normal = (math.cos(theta) * 0.78, 0.38 + 0.18 * along, math.sin(theta) * 0.78)
                normal_len = math.sqrt(sum(v * v for v in normal))
                normal = tuple(v / normal_len for v in normal)
                material = 2 if (j % 5 == 0 or rng.random() < 0.30) else 1
                b.add((x, y, z), normal, material, 0.0, h)

                # A few small white flecks settle along the top of the branch.
                if j % 4 == 0 and rng.random() < 0.11:
                    b.add((x, y + 0.014, z), normal, 5, 0.0, h)

    # Textured cylindrical bark trunk at the base.
    for _ in range(540):
        theta = rng.random() * math.tau
        y = rng.uniform(-2.03, -1.20)
        radius = rng.uniform(0.145, 0.205)
        normal = (math.cos(theta), 0.05, math.sin(theta))
        material = 4 if rng.random() < 0.38 else 3
        b.add((radius * math.cos(theta), y, radius * math.sin(theta)), normal, material, 0.0, 0.0)

    # Golden spiral tinsel: 3.8 turns, with a slight sinusoidal droop.
    for i in range(520):
        h = 0.06 + 0.88 * i / 519.0
        theta = h * math.tau * 3.8
        radius = tree_radius(h) * 0.985
        droop = 0.018 * (0.5 + 0.5 * math.sin(theta * 2.0))
        p = (math.cos(theta) * radius, -1.78 + h * 3.48 - droop, math.sin(theta) * radius)
        mat = 6 if i % 3 else 7
        b.add(p, (math.cos(theta), 0.3, math.sin(theta)), mat, 2.5, h)

    # Spherical ornament point clusters distributed over the outside cone.
    ornament_mats = [8, 8, 8, 9, 10]
    for idx in range(27):
        h = 0.14 + 0.74 * ((idx * 0.61803398875) % 1.0)
        theta = idx * 2.399963229728653
        radius = tree_radius(h) * 0.91
        center = np.array([math.cos(theta) * radius,
                           -1.78 + h * 3.48 - 0.015,
                           math.sin(theta) * radius], dtype=np.float32)
        mat = ornament_mats[idx % len(ornament_mats)]
        for k in range(22):
            yy = 1.0 - 2.0 * (k + 0.5) / 22.0
            a = k * 2.399963229728653
            rr = math.sqrt(max(0.0, 1.0 - yy * yy))
            normal = np.array([rr * math.cos(a), yy, rr * math.sin(a)], dtype=np.float32)
            p = center + normal * 0.078
            b.add(p, normal, mat, 3.5, h)

    # Lights near branch tips; each bulb gets an independent phase while rendering.
    light_colors = [11, 12, 13, 14, 15]
    for idx in range(118):
        h = 0.09 + 0.82 * ((idx * 0.754877666) % 1.0)
        theta = idx * 2.399963229728653
        radius = tree_radius(h) * rng.uniform(0.88, 1.04)
        p = (math.cos(theta) * radius, -1.78 + h * 3.48 - 0.06, math.sin(theta) * radius)
        material = light_colors[idx % len(light_colors)]
        b.add(p, (math.cos(theta), 0.4, math.sin(theta)), material, 4.5, h)

    # Gift boxes: samples on the six faces, with extra lines for ribbons/bows.
    gifts = [
        (-0.57, -2.04, 0.05, 0.35, 0.31, 0.31, 16, 20),
        (-0.19, -2.08, -0.37, 0.29, 0.25, 0.27, 17, 22),
        (0.34, -2.05, 0.20, 0.37, 0.34, 0.30, 18, 21),
        (0.67, -2.07, -0.14, 0.27, 0.24, 0.25, 19, 22),
    ]
    for gx, gy, gz, sx, sy, sz, box_mat, ribbon_mat in gifts:
        nx, ny, nz = 6, 5, 5
        # Gridded samples over the visible surfaces of each rectangular box.
        for face in range(6):
            for u in range(nx + 1):
                for v in range(ny + 1):
                    uu = -0.5 + u / nx
                    vv = -0.5 + v / ny
                    if face == 0: p, n = (gx + uu * sx, gy + vv * sy, gz + sz / 2), (0, 0, 1)
                    elif face == 1: p, n = (gx + uu * sx, gy + vv * sy, gz - sz / 2), (0, 0, -1)
                    elif face == 2: p, n = (gx + sx / 2, gy + uu * sy, gz + vv * sz), (1, 0, 0)
                    elif face == 3: p, n = (gx - sx / 2, gy + uu * sy, gz + vv * sz), (-1, 0, 0)
                    elif face == 4: p, n = (gx + uu * sx, gy + sy / 2, gz + vv * sz), (0, 1, 0)
                    else: p, n = (gx + uu * sx, gy - sy / 2, gz + vv * sz), (0, -1, 0)
                    b.add(p, n, box_mat, 5.5, 0.0)
        # Crossed ribbons across the top and down two visible sides.
        for k in range(17):
            q = -0.5 + k / 16.0
            b.add((gx + q * sx, gy + sy / 2 + 0.006, gz), (0, 1, 0), ribbon_mat, 5.5, 0.0)
            b.add((gx, gy + sy / 2 + 0.008, gz + q * sz), (0, 1, 0), ribbon_mat, 5.5, 0.0)
            b.add((gx + sx / 2 + 0.006, gy + q * sy, gz), (1, 0, 0), ribbon_mat, 5.5, 0.0)
        # Two loops and a knot, rendered as small gold/red ASCII clusters.
        for side in (-1, 1):
            for k in range(14):
                a = k * math.tau / 14
                p = (gx + side * 0.075 + math.cos(a) * 0.07,
                     gy + sy / 2 + 0.035 + math.sin(a) * 0.035,
                     gz)
                b.add(p, (0, 1, 0), ribbon_mat, 5.5, 0.0)

    # Five-point star outline and interior rays atop the tree.
    star_y = 1.83
    star_outline = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rad = 0.21 if i % 2 == 0 else 0.092
        star_outline.append((math.cos(a) * rad, star_y + math.sin(a) * rad, 0.0))
    for edge in range(10):
        p0 = star_outline[edge]
        p1 = star_outline[(edge + 1) % 10]
        for k in range(12):
            u = k / 12.0
            p = tuple(p0[j] * (1.0 - u) + p1[j] * u for j in range(3))
            b.add(p, (0.0, 0.0, -1.0), 23, 7.0, 1.0)
    for i in range(5):
        outer = star_outline[i * 2]
        for k in range(11):
            u = k / 11.0
            b.add((outer[0] * u, star_y + (outer[1] - star_y) * u, outer[2]),
                  (0, 0, -1), 23, 7.0, 1.0)

    return b.arrays()


def make_glyph_atlas(font: pygame.font.Font):
    """Pre-render ASCII glyphs as a normal-orientation, tintable atlas."""
    glyphs = {}
    for code in range(32, 127):
        char = chr(code)
        raw = font.render(char, True, (255, 255, 255))
        glyphs[code] = pygame.transform.smoothscale(raw, (CELL_W, CELL_H))
    return glyphs


def make_tinted_cache(font: pygame.font.Font, glyph_atlas):
    cache = {}
    for code in range(32, 127):
        raw_white = glyph_atlas[code]
        for mat in range(len(PALETTE)):
            for level_idx, level in enumerate(LIGHT_LEVELS):
                color = tuple(int(c) for c in np.clip(PALETTE[mat].astype(float) * level, 0, 255))
                surf = raw_white.copy()
                surf.fill((*color, 255), special_flags=pygame.BLEND_RGBA_MULT)
                cache[(code, mat, level_idx)] = surf
    return cache


def make_snow(count: int, rng: np.random.Generator):
    return {
        "x": rng.uniform(0, WIDTH, count).astype(np.float32),
        "y": rng.uniform(0, HEIGHT, count).astype(np.float32),
        "speed": rng.uniform(12.0, 55.0, count).astype(np.float32),
        "drift": rng.uniform(-9.0, 9.0, count).astype(np.float32),
        "phase": rng.uniform(0.0, math.tau, count).astype(np.float32),
        "kind": rng.integers(0, 4, count, dtype=np.int8),
    }


def elapsed_format(t: float) -> str:
    return f"t {t:05.2f}s"


def main() -> None:
    pygame.init()
    pygame.display.set_caption("christmas_tree.py · ASCII winter renderer")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont(["Consolas", "Menlo", "DejaVu Sans Mono", "Courier New"], FONT_SIZE)
    hud_font = pygame.font.SysFont(["Consolas", "Menlo", "DejaVu Sans Mono", "Courier New"], 14)
    glyph_atlas = make_glyph_atlas(font)  # all printable ASCII, normal orientation
    tinted = make_tinted_cache(font, glyph_atlas)
    points, normals, materials, stages, growth = build_scene()
    rng = np.random.default_rng(260116)
    snow = make_snow(235, rng)
    paused = False
    elapsed = 0.0
    last_ticks = time.perf_counter()
    message = "MERRY CHRISTMAS 2026"
    snow_chars = [".", "*", "+", "'"]
    light_dir = np.asarray([0.35, 0.72, -0.60], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    depth_buffer = np.empty((ROWS, COLS), dtype=np.float32)
    stage_durations = {2.5: 2.0, 3.5: 2.0, 4.5: 2.0,
                       5.5: 2.0, 7.0: 1.5}
    stage_groups = {onset: np.flatnonzero(np.isclose(stages, onset))
                    for onset in stage_durations}
    stage_reveal = np.zeros_like(stages)
    for group_ids in stage_groups.values():
        if group_ids.size:
            stage_reveal[group_ids] = np.linspace(0.0, 1.0, group_ids.size, dtype=np.float32)

    running = True
    while running:
        now = time.perf_counter()
        dt = min(0.06, now - last_ticks)
        last_ticks = now
        if not paused:
            elapsed += dt
        t = elapsed % LOOP_SECONDS
        rotation = (elapsed * 0.72) % math.tau
        angle_deg = math.degrees(rotation) % 360.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                    # Prevent the next frame from accumulating a long pause.
                    last_ticks = time.perf_counter()
                elif event.key == pygame.K_r:
                    elapsed = 0.0
                    last_ticks = time.perf_counter()
                elif event.key == pygame.K_s:
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    path = Path(__file__).resolve().parent / f"christmas_tree_{stamp}.png"
                    pygame.image.save(screen, path)
                    pygame.display.set_caption(f"Saved {path.name} · christmas_tree.py")

        screen.fill(BACKGROUND)
        depth_buffer.fill(np.inf)

        # Progressive stage envelopes. Elements remain visible after reveal;
        # the tree itself grows from trunk/base up toward its tip.
        tree_grow = smoothstep(0.0, 3.5, t)
        stage_visible = stages == 0.0
        for onset, duration in stage_durations.items():
            group_ids = stage_groups[onset]
            if group_ids.size:
                progress = smoothstep(onset, onset + duration, t)
                stage_visible[group_ids] = stage_reveal[group_ids] <= progress
        grow_mask = (stages != 0.0) | (growth <= tree_grow)
        visible = stage_visible & grow_mask

        c, s = math.cos(rotation), math.sin(rotation)
        rotated_x = points[:, 0] * c + points[:, 2] * s
        rotated_z = -points[:, 0] * s + points[:, 2] * c
        rotated_nx = normals[:, 0] * c + normals[:, 2] * s
        rotated_nz = -normals[:, 0] * s + normals[:, 2] * c
        depth = CAMERA_DISTANCE + rotated_z
        safe_depth = np.maximum(depth, 0.2)
        px = SCREEN_CX + rotated_x * FOCAL_LENGTH / safe_depth
        py = SCREEN_CY - points[:, 1] * FOCAL_LENGTH / safe_depth
        gx = np.floor(px / CELL_W).astype(np.int32)
        gy = np.floor(py / CELL_H).astype(np.int32)
        in_bounds = visible & (depth > 0.2) & (gx >= 0) & (gx < COLS) & (gy >= 0) & (gy < ROWS)

        # Vectorized z-buffer: keep the nearest point for each character cell.
        ids = np.flatnonzero(in_bounds)
        if ids.size:
            flat = gy[ids] * COLS + gx[ids]
            flat_depth = depth_buffer.ravel()
            np.minimum.at(flat_depth, flat, depth[ids])
            nearest = np.abs(depth[ids] - flat_depth[flat]) < 1.0e-4
            ids = ids[nearest]
            flat = flat[nearest]

            ndotl = (rotated_nx[ids] * light_dir[0] + normals[ids, 1] * light_dir[1]
                     + rotated_nz[ids] * light_dir[2])
            illumination = np.clip(0.34 + 0.66 * np.maximum(0.0, ndotl), 0.35, 1.0)
            # Light glyphs have an independent flicker factor.
            light_mask = (materials[ids] >= 11) & (materials[ids] <= 15)
            if np.any(light_mask):
                # Each bulb gets a stable independent phase from its scene index.
                pulse = 0.80 + 0.20 * (0.5 + 0.5 * np.sin(t * 5.4 + ids[light_mask] * 0.173))
                illumination[light_mask] *= pulse
            levels = np.clip(np.rint((illumination - 0.35) / 0.65 * 3.0), 0, 3).astype(np.int8)
            luminance = np.clip(illumination * (0.55 + 0.45 * (materials[ids] % 4) / 3.0), 0, 1)
            char_ids = np.clip((luminance * (len(RAMP) - 1)).astype(np.int32), 0, len(RAMP) - 1)
            for i, cell in enumerate(flat):
                row, col = divmod(int(cell), COLS)
                glyph = RAMP[int(char_ids[i])]
                code = ord(glyph)
                mat = int(materials[ids[i]])
                screen.blit(tinted[(code, mat, int(levels[i]))], (col * CELL_W, row * CELL_H))

        # Snow is a separate screen-space layer so it falls across the full view.
        for i in range(len(snow["x"])):
            tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 2.8 + float(snow["phase"][i])))
            level = min(3, max(0, int(tw * 4)))
            ch = snow_chars[int(snow["kind"][i])]
            screen.blit(tinted[(ord(ch), 24, level)],
                        (int(snow["x"][i]) // CELL_W * CELL_W,
                         int(snow["y"][i]) // CELL_H * CELL_H))
            if not paused:
                snow["y"][i] += snow["speed"][i] * dt
                snow["x"][i] += (snow["drift"][i] + 12.0 * math.sin(t + snow["phase"][i])) * dt
                if snow["y"][i] >= HEIGHT:
                    snow["y"][i] = -CELL_H
                    snow["x"][i] = rng.uniform(0, WIDTH)
                if snow["x"][i] < 0:
                    snow["x"][i] = WIDTH - 1
                elif snow["x"][i] >= WIDTH:
                    snow["x"][i] = 0

        # Star ignition flash and the persistent ASCII topper.
        if t >= 7.0:
            flash = max(0.0, 1.0 - abs(t - 7.22) / 0.22)
            sx = int(SCREEN_CX / CELL_W)
            sy = int((SCREEN_CY - 1.88 * FOCAL_LENGTH / CAMERA_DISTANCE) / CELL_H)
            star_surface = hud_font.render("*", True, (255, 245, 185) if flash < .3 else (255, 255, 245))
            for ray in range(8):
                a = ray * math.tau / 8
                rx = int(sx + math.cos(a) * (1 + flash * 2))
                ry = int(sy + math.sin(a) * (1 + flash * 2))
                if 0 <= rx < COLS and 0 <= ry < ROWS:
                    screen.blit(tinted[(ord("+"), 23, 3)], (rx * CELL_W, ry * CELL_H))
            if 0 <= sy < ROWS:
                screen.blit(star_surface, (sx * CELL_W, sy * CELL_H))

        # Message is written beneath the trunk one character at a time, with a
        # red/gold/green cycling palette and a moving highlight wave.
        letters = min(len(message), max(0, int((t - 8.5) / 3.0 * len(message))))
        if letters:
            row = 66
            start_col = (COLS - len(message)) // 2
            for i, ch in enumerate(message[:letters]):
                wave = 0.5 + 0.5 * math.sin(t * 5.0 - i * 0.45)
                mat = (8, 9, 2)[(i + int(t * 1.3 + wave)) % 3]
                level = int(np.clip(round(1 + wave * 2), 0, 3))
                screen.blit(tinted[(ord(ch), mat, level)], ((start_col + i) * CELL_W, row * CELL_H))

        # Minimal HUD; all text remains aligned to the 88 x 74 character grid.
        rotation_text = f"rotation {angle_deg:06.2f}°"
        light_count = int(118 * smoothstep(4.5, 6.5, t))
        dim = (88, 101, 116)
        bright_dim = (114, 128, 143)
        hud_elapsed = hud_font.render(elapsed_format(t), True, dim)
        screen.blit(hud_elapsed, (WIDTH - hud_elapsed.get_width() - 12, 8))
        hud_stats = hud_font.render(
            f"{rotation_text}   lights {light_count:03d}   letters {letters:02d}", True, bright_dim)
        screen.blit(hud_stats, (10, HEIGHT - CELL_H - 6))
        if paused:
            pause = hud_font.render("PAUSED  ·  SPACE to resume", True, (175, 183, 190))
            screen.blit(pause, (WIDTH // 2 - pause.get_width() // 2, HEIGHT // 2))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
