import math
import random
import sys
from dataclasses import dataclass

import numpy as np
import pygame
from pygame.locals import DOUBLEBUF, OPENGL, RESIZABLE
from OpenGL.GL import *
from OpenGL.GLU import *

WINDOW_WIDTH = 1360
WINDOW_HEIGHT = 860
SIDEBAR_WIDTH = 350
FPS = 60
TEXTURE_WIDTH = 512
TEXTURE_HEIGHT = 256

BG = (8, 12, 22)
PANEL = (15, 21, 34)
PANEL_LIGHT = (22, 30, 47)
BORDER = (43, 55, 76)
TEXT = (235, 240, 248)
MUTED = (139, 153, 175)
BLUE = (91, 143, 255)
BLUE_HOVER = (111, 160, 255)
ORANGE = (255, 119, 65)
GREEN = (111, 211, 165)


@dataclass
class Star:
    name: str
    radius: float = 1.0
    mass: float = 1.0
    temperature: float = 5778.0
    luminosity: float = 1.0
    age: float = 4.6
    metallicity: float = 0.0
    rot_speed: float = 20.0
    oblateness: float = 0.02
    code: str = "G2V"
    texture_id: int = 0
    spin_angle: float = 0.0


DEFAULT_STAR_A = Star("Звезда A")
DEFAULT_STAR_B = Star(
    "Звезда B",
    radius=0.72,
    mass=0.65,
    temperature=4300.0,
    luminosity=0.22,
    age=4.6,
    metallicity=0.0,
    rot_speed=35.0,
    oblateness=0.015,
    code="K5V",
)

STAR_FIELDS = [
    ("radius", "Радиус", "R", "1.0"),
    ("mass", "Масса", "M", "1.0"),
    ("temperature", "Температура", "K", "5778"),
    ("luminosity", "Светимость", "L", "1.0"),
    ("age", "Возраст", "млрд лет", "4.6"),
    ("metallicity", "Металличность", "[Fe / H]", "0.0"),
    ("rot_speed", "Скорость вращения", "км/с", "20"),
    ("oblateness", "Сплющенность", "0–0.8", "0.02"),
    ("code", "Код классификации", "", "G2V"),
]
SYSTEM_FIELDS = [
    ("distance", "Расстояние между звёздами", "а.е."),
    ("mutual_rot_speed", "Скорость вращения пары", "°/с"),
]


def periodic_value_noise(width, height, cells_x, cells_y, rng):
    grid = rng.random((cells_y, cells_x), dtype=np.float32)

    x = np.arange(width, dtype=np.float32) * (cells_x / width)
    y = np.arange(height, dtype=np.float32) * (cells_y / height)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    tx = x - x0
    ty = y - y0

    tx = tx * tx * (3.0 - 2.0 * tx)
    ty = ty * ty * (3.0 - 2.0 * ty)

    x1 = (x0 + 1) % cells_x
    y1 = (y0 + 1) % cells_y
    x0 %= cells_x
    y0 %= cells_y

    a = grid[y0[:, None], x0[None, :]]
    b = grid[y0[:, None], x1[None, :]]
    c = grid[y1[:, None], x0[None, :]]
    d = grid[y1[:, None], x1[None, :]]

    tx2 = tx[None, :]
    ty2 = ty[:, None]
    top = a * (1.0 - tx2) + b * tx2
    bottom = c * (1.0 - tx2) + d * tx2
    return top * (1.0 - ty2) + bottom * ty2


def periodic_fbm(width, height, seed):
    rng = np.random.default_rng(seed)
    result = np.zeros((height, width), dtype=np.float32)
    amplitude = 1.0
    total_amplitude = 0.0

    for cells in (4, 8, 16, 32, 64):
        result += periodic_value_noise(width, height, cells, max(2, cells // 2), rng) * amplitude
        total_amplitude += amplitude
        amplitude *= 0.52

    result /= total_amplitude
    low = periodic_value_noise(width, height, 5, 3, rng)
    return np.clip(result * 0.78 + low * 0.22, 0.0, 1.0)


def blackbody_rgb(kelvin):
    t = max(1000.0, min(40000.0, float(kelvin))) / 100.0

    if t <= 66:
        red = 255.0
        green = 99.4708025861 * math.log(max(t, 1.0)) - 161.1195681661
        blue = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    else:
        red = 329.698727446 * ((t - 60) ** -0.1332047592)
        green = 288.1221695283 * ((t - 60) ** -0.0755148492)
        blue = 255.0

    return np.clip(np.array([red, green, blue], dtype=np.float32) / 255.0, 0.0, 1.0)


def create_procedural_texture(width=TEXTURE_WIDTH, height=TEXTURE_HEIGHT, temperature=5778.0, seed=1):
    noise = periodic_fbm(width, height, seed)

    y = np.linspace(0.0, 1.0, height, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, endpoint=False, dtype=np.float32)[None, :]
    granulation = np.sin(x * 2.0 * np.pi * 13.0 + noise * 5.0) * np.sin(
        y * 2.0 * np.pi * 9.0 + noise * 4.0
    )

    intensity = 0.72 + noise * 0.34 + granulation * 0.045
    intensity = np.clip(intensity, 0.43, 1.08)

    base_color = blackbody_rgb(temperature)
    rgb = intensity[:, :, None] * base_color[None, None, :]

    rgb[:, :, 0] *= 1.0 + (noise - 0.5) * 0.10
    rgb[:, :, 1] *= 1.0 + (noise - 0.5) * 0.045
    rgb[:, :, 2] *= 1.0 - (noise - 0.5) * 0.035

    tex_data = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    tex_data = np.ascontiguousarray(tex_data)

    texture_id = glGenTextures(1)
    glBindTexture(GL_TEXTURE_2D, texture_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE)
    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGB,
        width,
        height,
        0,
        GL_RGB,
        GL_UNSIGNED_BYTE,
        tex_data,
    )
    glBindTexture(GL_TEXTURE_2D, 0)
    return texture_id


# Opengl
def init_opengl(width, height):
    glViewport(SIDEBAR_WIDTH, 0, max(1, width - SIDEBAR_WIDTH), height)
    glEnable(GL_DEPTH_TEST)
    glDepthFunc(GL_LEQUAL)
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glShadeModel(GL_SMOOTH)
    glClearColor(0.018, 0.025, 0.045, 1.0)

    glEnable(GL_LIGHTING)
    glEnable(GL_LIGHT0)
    glLightfv(GL_LIGHT0, GL_AMBIENT, (0.22, 0.22, 0.25, 1.0))
    glLightfv(GL_LIGHT0, GL_DIFFUSE, (1.0, 0.96, 0.90, 1.0))
    glLightfv(GL_LIGHT0, GL_POSITION, (0.0, 4.0, 8.0, 1.0))

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    aspect = max(1, width - SIDEBAR_WIDTH) / max(1, height)
    gluPerspective(44.0, aspect, 0.1, 100.0)
    glMatrixMode(GL_MODELVIEW)


def draw_starfield(width, height):
    random.seed(17)
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glPointSize(1.4)
    glBegin(GL_POINTS)
    for _ in range(260):
        x = random.uniform(-8.0, 8.0)
        y = random.uniform(-5.0, 5.0)
        z = random.uniform(-19.0, -8.0)
        brightness = random.uniform(0.28, 0.8)
        glColor4f(brightness * 0.72, brightness * 0.82, brightness, 0.8)
        glVertex3f(x, y, z)
    glEnd()
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_LIGHTING)


def draw_orbit(radius, color, inclination=0.56):
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glLineWidth(1.25)
    glColor4f(color[0], color[1], color[2], 0.52)
    glBegin(GL_LINE_LOOP)
    for i in range(180):
        a = (2.0 * math.pi * i) / 180.0
        x = radius * math.cos(a)
        y = radius * math.sin(a) * inclination
        z = radius * math.sin(a) * math.sqrt(1.0 - inclination * inclination)
        glVertex3f(x, y, z)
    glEnd()
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_LIGHTING)


def draw_glow(radius, color, intensity=1.0):
    glDisable(GL_LIGHTING)
    glDisable(GL_TEXTURE_2D)
    glEnable(GL_BLEND)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE)
    glDepthMask(GL_FALSE)
    glBegin(GL_TRIANGLE_FAN)
    glColor4f(color[0], color[1], color[2], min(0.42, 0.18 * intensity))
    glVertex3f(0.0, 0.0, 0.0)
    for i in range(49):
        a = (2.0 * math.pi * i) / 48.0
        glColor4f(color[0], color[1], color[2], 0.0)
        glow_radius = radius * (2.35 + min(0.6, intensity * 0.25))
        glVertex3f(math.cos(a) * glow_radius, math.sin(a) * glow_radius, 0.0)
    glEnd()
    glDepthMask(GL_TRUE)
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    glEnable(GL_TEXTURE_2D)
    glEnable(GL_LIGHTING)


def star_render_radius(radius):
    return max(0.16, min(1.05, 0.42 * math.sqrt(max(0.05, radius))))


def draw_one_star(star, position, quadric):
    r = star_render_radius(star.radius)
    color = blackbody_rgb(star.temperature)
    luminosity_factor = max(0.35, min(2.0, math.sqrt(max(0.01, star.luminosity))))

    glPushMatrix()
    glTranslatef(position[0], position[1], position[2])

    glPushMatrix()
    glTranslatef(0.0, 0.0, -0.12)
    draw_glow(r, color, luminosity_factor)
    glPopMatrix()

    glRotatef(star.spin_angle, 0.0, 1.0, 0.0)
    flatten = max(0.0, min(0.8, star.oblateness))
    glScalef(1.0 - flatten, 1.0, 1.0 - flatten)

    glBindTexture(GL_TEXTURE_2D, star.texture_id)
    glColor4f(1.0, 1.0, 1.0, 1.0)
    emission = (
        float(color[0]) * 0.15 * luminosity_factor,
        float(color[1]) * 0.15 * luminosity_factor,
        float(color[2]) * 0.15 * luminosity_factor,
        1.0,
    )
    glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, emission)
    gluSphere(quadric, r, 72, 48)
    glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, (0.0, 0.0, 0.0, 1.0))
    glBindTexture(GL_TEXTURE_2D, 0)
    glPopMatrix()


def render_scene(width, height, stars, binary_mode, distance, orbit_angle, camera_distance, quadric):
    glViewport(SIDEBAR_WIDTH, 0, max(1, width - SIDEBAR_WIDTH), height)
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    aspect = max(1, width - SIDEBAR_WIDTH) / max(1, height)
    gluPerspective(44.0, aspect, 0.1, 100.0)

    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    glTranslatef(0.0, 0.0, -camera_distance)

    draw_starfield(width, height)

    if binary_mode:
        m_a = max(0.001, stars[0].mass)
        m_b = max(0.001, stars[1].mass)
        total_mass = m_a + m_b
        separation = max(0.2, distance * 1.15)
        orbit_a = separation * (m_b / total_mass)
        orbit_b = separation * (m_a / total_mass)

        draw_orbit(orbit_a, (0.95, 0.58, 0.32))
        draw_orbit(orbit_b, (0.54, 0.68, 1.0))

        angle = math.radians(orbit_angle)
        c = 0.56
        s = math.sqrt(1.0 - c * c)

        def position(rad, sign):
            a = angle + (math.pi if sign < 0 else 0.0)
            return (
                rad * math.cos(a),
                rad * math.sin(a) * c,
                rad * math.sin(a) * s,
            )

        pos_a = position(orbit_a, -1)
        pos_b = position(orbit_b, 1)
        draw_one_star(stars[0], pos_a, quadric)
        draw_one_star(stars[1], pos_b, quadric)
    else:
        draw_one_star(stars[0], (0.0, 0.0, 0.0), quadric)


def get_font(size, bold=True):
    names = ["SF Pro Display", "SF Pro Text", "SF Pro", "Segoe UI", "Arial"]
    for name in names:
        path = pygame.font.match_font(name, bold=True)
        if path:
            return pygame.font.Font(path, size)
    fallback = pygame.font.Font(None, size)
    fallback.set_bold(True)
    return fallback


class StarApp:
    def __init__(self):
        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("Star Rendering 3D")
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
        self.width = WINDOW_WIDTH
        self.height = WINDOW_HEIGHT
        self.screen = pygame.display.set_mode((self.width, self.height), DOUBLEBUF | OPENGL | RESIZABLE)

        self.font_small = get_font(13)
        self.font = get_font(15)
        self.font_medium = get_font(18, True)
        self.font_title = get_font(23, True)
        self.font_big = get_font(28, True)

        self.stars = [Star(**vars(DEFAULT_STAR_A)), Star(**vars(DEFAULT_STAR_B))]
        self.binary_mode = True
        self.playing = True
        self.orbit_angle = 0.0
        self.orbit_speed_multiplier = 1.0
        self.distance = 2.53
        self.mutual_rot_speed = 8.0
        self.camera_distance = 8.4
        self.quadric = gluNewQuadric()
        gluQuadricTexture(self.quadric, GL_TRUE)
        gluQuadricNormals(self.quadric, GLU_SMOOTH)

        self.stars[0].texture_id = create_procedural_texture(temperature=self.stars[0].temperature, seed=13)
        self.stars[1].texture_id = create_procedural_texture(temperature=self.stars[1].temperature, seed=27)

        self.modal_open = False
        self.modal_tab = 0
        self.active_input = None
        self.edit_buffers = {}
        self.field_rects = {}
        self.button_rects = {}
        self.slider_rect = pygame.Rect(28, 0, 270, 8)
        self.dragging_slider = False
        self.clock = pygame.time.Clock()
        self.running = True
        self.hovered = None

        init_opengl(self.width, self.height)

    def refresh_edit_buffers(self):
        self.edit_buffers.clear()
        for index, star in enumerate(self.stars):
            for key, _, _, _ in STAR_FIELDS:
                self.edit_buffers[(index, key)] = str(getattr(star, key))
        self.edit_buffers[(-1, "distance")] = str(self.distance)
        self.edit_buffers[(-1, "mutual_rot_speed")] = str(self.mutual_rot_speed)

    def rebuild_star_textures(self):
        for i, star in enumerate(self.stars):
            if star.texture_id:
                glDeleteTextures([star.texture_id])
            star.texture_id = create_procedural_texture(
                temperature=star.temperature,
                seed=13 + i * 14 + int(star.temperature) % 997,
            )

    def apply_parameters(self):
        try:
            for index, star in enumerate(self.stars):
                for key, _, _, _ in STAR_FIELDS:
                    raw = self.edit_buffers.get((index, key), str(getattr(star, key))).strip()
                    if key == "code":
                        setattr(star, key, raw[:20] or "-")
                    else:
                        value = float(raw.replace(",", "."))
                        if not math.isfinite(value):
                            raise ValueError
                        if key in ("radius", "mass", "temperature") and value <= 0:
                            raise ValueError
                        if key in ("luminosity", "age", "rot_speed") and value < 0:
                            raise ValueError
                        if key == "oblateness":
                            value = max(0.0, min(0.8, value))
                        setattr(star, key, value)

            self.distance = max(0.1, float(self.edit_buffers[(-1, "distance")].replace(",", ".")))
            self.mutual_rot_speed = max(0.0, float(self.edit_buffers[(-1, "mutual_rot_speed")].replace(",", ".")))
            if not math.isfinite(self.distance) or not math.isfinite(self.mutual_rot_speed):
                raise ValueError
        except (ValueError, KeyError):
            self.show_message("числа должны быть корректными,радиус/масса/температура > 0")
            return

        self.rebuild_star_textures()
        self.modal_open = False
        self.active_input = None

    def show_message(self, message):
        self.message = message
        self.message_timer = 3.5

    def open_editor(self):
        self.refresh_edit_buffers()
        self.modal_open = True
        self.active_input = None

    def set_button(self, name, rect):
        self.button_rects[name] = pygame.Rect(rect)

    def draw_text(self, surface, value, x, y, font=None, color=TEXT):
        font = font or self.font
        image = font.render(str(value), True, color)
        surface.blit(image, (int(x), int(y)))
        return image.get_width()

    def draw_round_rect(self, surface, color, rect, radius=10, border=None, width=1):
        pygame.draw.rect(surface, color, rect, border_radius=radius)
        if border:
            pygame.draw.rect(surface, border, rect, width, border_radius=radius)

    def draw_button(self, surface, name, rect, label, active=False, accent=False, small=False):
        rect = pygame.Rect(rect)
        self.set_button(name, rect)
        mouse = pygame.mouse.get_pos()
        hovered = rect.collidepoint(mouse)
        if accent:
            color = BLUE_HOVER if hovered else BLUE
        elif active:
            color = (36, 55, 84) if not hovered else (44, 66, 99)
        else:
            color = PANEL_LIGHT if not hovered else (32, 43, 64)
        border = BLUE if active or accent else BORDER
        self.draw_round_rect(surface, color, rect, 9, border, 1)
        font = self.font_small if small else self.font
        txt = font.render(label, True, (255, 255, 255) if accent or active else TEXT)
        surface.blit(txt, txt.get_rect(center=rect.center))

    def draw_sidebar(self, surface):
        pygame.draw.rect(surface, PANEL, (0, 0, SIDEBAR_WIDTH, self.height))
        pygame.draw.line(surface, BORDER, (SIDEBAR_WIDTH - 1, 0), (SIDEBAR_WIDTH - 1, self.height), 1)

        self.draw_text(surface, "Star Rendering 3D", 24, 25, self.font_title)
        pygame.draw.line(surface, BORDER, (24, 78), (SIDEBAR_WIDTH - 24, 78), 1)

        self.draw_text(surface, "ТИП СИСТЕМЫ", 25, 105, self.font_small, MUTED)
        self.draw_button(surface, "mode_single", (24, 130, 145, 39), "ОДИНОЧНАЯ", active=not self.binary_mode, small=True)
        self.draw_button(surface, "mode_binary", (181, 130, 145, 39), "ДВОЙНАЯ", active=self.binary_mode, small=True)

        self.draw_button(surface, "edit", (24, 190, 302, 45), "ПАРАМЕТРЫ ЗВЁЗД", accent=True)

        self.draw_text(surface, "АНИМАЦИЯ", 25, 263, self.font_small, MUTED)
        play_label = "ПАУЗА" if self.playing else "ПРОДОЛЖИТЬ"
        self.draw_button(surface, "play", (24, 287, 145, 40), play_label, active=self.playing, small=True)
        self.draw_button(surface, "reset", (181, 287, 145, 40), "СБРОСИТЬ ВИД", small=True)

        self.draw_text(surface, "СКОРОСТЬ ОРБИТЫ", 25, 359, self.font_small, MUTED)
        speed_label = f"{self.orbit_speed_multiplier:.1f}×"
        self.draw_text(surface, speed_label, 288, 357, self.font, TEXT)
        track = pygame.Rect(28, 394, 270, 5)
        pygame.draw.rect(surface, (49, 61, 82), track, border_radius=4)
        fill_width = int((self.orbit_speed_multiplier - 0.1) / 2.9 * track.width)
        pygame.draw.rect(surface, BLUE, (track.x, track.y, max(0, fill_width), track.height), border_radius=4)
        knob_x = track.x + fill_width
        pygame.draw.circle(surface, (231, 238, 250), (knob_x, track.centery), 7)
        self.slider_rect = pygame.Rect(track.x, track.y - 12, track.width, 29)
        self.draw_text(surface, "0.1×", 25, 415, self.font_small, MUTED)
        self.draw_text(surface, "3.0×", 275, 415, self.font_small, MUTED)

        pygame.draw.line(surface, BORDER, (24, 456), (SIDEBAR_WIDTH - 24, 456), 1)
        self.draw_text(surface, "ТЕКУЩАЯ СИСТЕМА", 25, 477, self.font_small, MUTED)

        if self.binary_mode:
            self.draw_text(surface, "Две звезды", 25, 509, self.font_medium)
            self.draw_text(surface, f"Расстояние  {self.distance:.2f} а.е.", 25, 541, self.font)
            self.draw_text(surface, f"Орбитальная скорость  {self.mutual_rot_speed:.1f}°/с", 25, 568, self.font)
            self.draw_text(surface, f"Фаза орбиты  {self.orbit_angle % 360:.1f}°", 25, 595, self.font)
        else:
            self.draw_text(surface, "Одна звезда", 25, 509, self.font_medium)
            self.draw_text(surface, f"Класс  {self.stars[0].code}", 25, 541, self.font)
            self.draw_text(surface, f"Температура  {self.stars[0].temperature:.0f} K", 25, 568, self.font)
            self.draw_text(surface, f"Радиус  {self.stars[0].radius:g} R", 25, 595, self.font)


    def field_box(self, surface, key, label, unit, rect, value, active=False):
        rect = pygame.Rect(rect)
        self.field_rects[key] = rect
        self.draw_text(surface, label, rect.x, rect.y - 20, self.font_small, MUTED)
        self.draw_round_rect(surface, (10, 15, 25), rect, 7, BLUE if active else BORDER, 1)

        text_left = rect.x + 10
        text_right = rect.right - 9
        unit_image = None
        if unit:
            unit_image = self.font_small.render(unit, True, MUTED)
            unit_x = rect.right - unit_image.get_width() - 9
            text_right = unit_x - 8

        text_y = rect.y + (rect.height - self.font.get_height()) // 2
        available_width = max(1, text_right - text_left)
        shown = str(value)
        rendered = self.font.render(shown, True, TEXT)

        while shown and rendered.get_width() > available_width - (3 if active else 0):
            shown = shown[1:]
            rendered = self.font.render(shown, True, TEXT)

        old_clip = surface.get_clip()
        text_clip = pygame.Rect(text_left, rect.y + 3, available_width, rect.height - 6)
        surface.set_clip(text_clip)
        surface.blit(rendered, (text_left, text_y))

        if active and (pygame.time.get_ticks() % 1000) < 550:
            cursor_x = min(text_right - 1, text_left + rendered.get_width() + 1)
            cursor_top = rect.y + 8
            cursor_bottom = rect.bottom - 8
            pygame.draw.line(surface, (255, 255, 255), (cursor_x, cursor_top), (cursor_x, cursor_bottom), 2)

        surface.set_clip(old_clip)
        if unit_image is not None:
            surface.blit(unit_image, (rect.right - unit_image.get_width() - 9, rect.y + 9))

    def draw_editor(self, surface):
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((1, 4, 10, 178))
        surface.blit(overlay, (0, 0))

        modal_w = min(850, self.width - 80)
        modal_h = min(730, self.height - 70)
        modal = pygame.Rect((self.width - modal_w) // 2, (self.height - modal_h) // 2, modal_w, modal_h)
        self.draw_round_rect(surface, (17, 24, 38), modal, 16, (55, 69, 92), 1)

        self.draw_text(surface, "Параметры звёзд", modal.x + 30, modal.y + 22, self.font_title)

        tab_y = modal.y + 76
        self.draw_button(surface, "tab_a", (modal.x + 30, tab_y, 150, 38), "ЗВЕЗДА A", active=self.modal_tab == 0, small=True)
        self.draw_button(
            surface,
            "tab_b",
            (modal.x + 192, tab_y, 150, 38),
            "ЗВЕЗДА B",
            active=self.modal_tab == 1,
            small=True,
        )

        star_index = self.modal_tab
        star_fields = STAR_FIELDS
        col_gap = 35
        cell_w = (modal.w - 60 - col_gap) // 2
        left_x = modal.x + 30
        right_x = left_x + cell_w + col_gap
        fields_top = tab_y + 85
        row_gap = 69
        self.field_rects.clear()

        for i, (key, label, unit, _default) in enumerate(star_fields):
            col = 0 if i < 5 else 1
            row = i if i < 5 else i - 5
            x = left_x if col == 0 else right_x
            y = fields_top + row * row_gap
            box = pygame.Rect(x, y, cell_w - 8, 34)
            self.field_box(
                surface,
                (star_index, key),
                label,
                unit,
                box,
                self.edit_buffers.get((star_index, key), str(getattr(self.stars[star_index], key))),
                active=self.active_input == (star_index, key),
            )

        system_y = fields_top + 5 * row_gap + 8
        pygame.draw.line(surface, BORDER, (modal.x + 30, system_y), (modal.right - 30, system_y), 1)
        self.draw_text(surface, "ПАРАМЕТРЫ СИСТЕМЫ", modal.x + 30, system_y + 16, self.font_small, MUTED)

        sys_box_w = (modal.w - 95) // 2
        for i, (key, label, unit) in enumerate(SYSTEM_FIELDS):
            x = modal.x + 30 + i * (sys_box_w + 35)
            y = system_y + 65
            box = pygame.Rect(x, y, sys_box_w, 36)
            value = self.edit_buffers.get((-1, key), str(getattr(self, key)))
            self.field_box(surface, (-1, key), label, unit, box, value, active=self.active_input == (-1, key))

        buttons_y = modal.bottom - 58
        self.draw_button(surface, "cancel", (modal.right - 270, buttons_y, 110, 38), "ОТМЕНА", small=True)
        self.draw_button(surface, "apply", (modal.right - 145, buttons_y, 115, 38), "ПРИМЕНИТЬ", accent=True, small=True)

    def draw_hud(self, surface):
        label = "ДВОЙНАЯ ЗВЁЗДНАЯ СИСТЕМА" if self.binary_mode else "ОДИНОЧНАЯ ЗВЕЗДА"
        self.draw_text(surface, label, SIDEBAR_WIDTH + 28, 24, self.font_small, (180, 193, 214))
        status = "АНИМАЦИЯ ВКЛЮЧЕНА" if self.playing else "ПАУЗА"
        status_color = GREEN if self.playing else MUTED
        status_width = self.font_small.size(status)[0]
        self.draw_text(surface, status, self.width - status_width - 30, 24, self.font_small, status_color)

        if self.binary_mode:
            legend_y = self.height - 48
            pygame.draw.circle(surface, ORANGE, (SIDEBAR_WIDTH + 34, legend_y + 7), 5)
            self.draw_text(surface, f"Звезда A  {self.stars[0].code}", SIDEBAR_WIDTH + 47, legend_y, self.font_small, MUTED)
            pygame.draw.circle(surface, (151, 185, 255), (SIDEBAR_WIDTH + 190, legend_y + 7), 5)
            self.draw_text(surface, f"Звезда B  {self.stars[1].code}", SIDEBAR_WIDTH + 203, legend_y, self.font_small, MUTED)
            self.draw_text(surface, "Центр масс системы", SIDEBAR_WIDTH + 350, legend_y, self.font_small, MUTED)

    def draw_ui(self):
        surface = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self.button_rects.clear()
        self.draw_sidebar(surface)
        self.draw_hud(surface)
        if self.modal_open:
            self.draw_editor(surface)
        if getattr(self, "message_timer", 0) > 0:
            message = getattr(self, "message", "")
            box = pygame.Rect(SIDEBAR_WIDTH + 25, self.height - 92, min(self.width - SIDEBAR_WIDTH - 50, 760), 38)
            self.draw_round_rect(surface, (54, 39, 27), box, 8, (153, 104, 57), 1)
            self.draw_text(surface, message, box.x + 12, box.y + 10, self.font_small, (255, 221, 175))
        return surface

    def blit_ui_opengl(self, surface):
        glViewport(0, 0, self.width, self.height)
        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glRasterPos2f(-1.0, -1.0)
        pixels = pygame.image.tostring(surface, "RGBA", True)
        glDrawPixels(self.width, self.height, GL_RGBA, GL_UNSIGNED_BYTE, pixels)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_LIGHTING)

    def handle_click(self, position):
        if self.modal_open:
            for key, rect in self.field_rects.items():
                if rect.collidepoint(position):
                    self.active_input = key
                    return

        for name, rect in self.button_rects.items():
            if not rect.collidepoint(position):
                continue
            if name == "mode_single":
                self.binary_mode = False
            elif name == "mode_binary":
                self.binary_mode = True
            elif name == "edit":
                self.open_editor()
            elif name == "play":
                self.playing = not self.playing
            elif name == "reset":
                self.camera_distance = 8.4
                self.orbit_angle = 0.0
                self.orbit_speed_multiplier = 1.0
            elif name == "tab_a":
                self.modal_tab = 0
                self.active_input = None
            elif name == "tab_b":
                self.modal_tab = 1
                self.active_input = None
            elif name == "cancel":
                self.modal_open = False
                self.active_input = None
            elif name == "apply":
                self.apply_parameters()
            return

        if not self.modal_open and self.slider_rect.collidepoint(position):
            self.dragging_slider = True
            self.update_slider(position[0])
        elif self.modal_open:
            self.active_input = None

    def update_slider(self, mouse_x):
        track_x = 28
        track_w = 270
        fraction = max(0.0, min(1.0, (mouse_x - track_x) / track_w))
        self.orbit_speed_multiplier = 0.1 + fraction * 2.9

    def handle_text_key(self, event):
        if not self.modal_open:
            if event.key == pygame.K_ESCAPE:
                self.running = False
            return

        if event.key == pygame.K_ESCAPE:
            self.modal_open = False
            self.active_input = None
        elif event.key == pygame.K_RETURN or event.key == pygame.K_KP_ENTER:
            self.apply_parameters()
        elif event.key == pygame.K_TAB:
            keys = list(self.field_rects.keys())
            if keys:
                if self.active_input in keys:
                    index = (keys.index(self.active_input) + 1) % len(keys)
                else:
                    index = 0
                self.active_input = keys[index]
        elif self.active_input is not None:
            current = self.edit_buffers.get(self.active_input, "")
            if event.key == pygame.K_BACKSPACE:
                self.edit_buffers[self.active_input] = current[:-1]
            elif event.key == pygame.K_DELETE:
                self.edit_buffers[self.active_input] = ""
            elif event.key == pygame.K_v and (pygame.key.get_mods() & pygame.KMOD_CTRL):
                try:
                    pasted = pygame.scrap.get(pygame.SCRAP_TEXT)
                    if pasted:
                        self.edit_buffers[self.active_input] = current + pasted.decode("utf-8", errors="ignore").strip()
                except pygame.error:
                    pass

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.VIDEORESIZE:
            self.width = max(1000, event.w)
            self.height = max(650, event.h)
            self.screen = pygame.display.set_mode((self.width, self.height), DOUBLEBUF | OPENGL | RESIZABLE)
            init_opengl(self.width, self.height)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.handle_click(event.pos)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging_slider = False
        elif event.type == pygame.MOUSEMOTION and self.dragging_slider:
            self.update_slider(event.pos[0])
        elif event.type == pygame.MOUSEWHEEL:
            if not self.modal_open:
                self.camera_distance = max(4.0, min(20.0, self.camera_distance - event.y * 0.45))
        elif event.type == pygame.KEYDOWN:
            self.handle_text_key(event)
        elif event.type == pygame.TEXTINPUT and self.modal_open and self.active_input is not None:
            current = self.edit_buffers.get(self.active_input, "")
            if len(current) < 28 and event.text.isprintable():
                self.edit_buffers[self.active_input] = current + event.text

    def run(self):
        pygame.key.start_text_input()
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                self.handle_event(event)

            if self.playing:
                self.orbit_angle = (self.orbit_angle + self.mutual_rot_speed * self.orbit_speed_multiplier * dt) % 360.0
                for star in self.stars:
                    spin_degrees_per_second = max(0.0, min(150.0, star.rot_speed * 0.28))
                    star.spin_angle = (star.spin_angle + spin_degrees_per_second * dt) % 360.0

            if self.binary_mode:
                desired_camera = max(8.4, min(17.0, 6.0 + self.distance * 0.85))
                self.camera_distance += (desired_camera - self.camera_distance) * min(1.0, dt * 2.0)

            render_scene(
                self.width,
                self.height,
                self.stars,
                self.binary_mode,
                self.distance,
                self.orbit_angle,
                self.camera_distance,
                self.quadric,
            )
            ui = self.draw_ui()
            self.blit_ui_opengl(ui)
            pygame.display.flip()

            if getattr(self, "message_timer", 0) > 0:
                self.message_timer = max(0.0, self.message_timer - dt)

        self.close()

    def close(self):
        for star in self.stars:
            if star.texture_id:
                glDeleteTextures([star.texture_id])
        if self.quadric:
            gluDeleteQuadric(self.quadric)
        pygame.key.stop_text_input()
        pygame.quit()


def main():
    try:
        StarApp().run()
    except Exception as error:
        pygame.quit()
        print("Ошибка запуска star_rendering_3d:", error)
        raise


if __name__ == "__main__":
    main()