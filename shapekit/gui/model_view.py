"""3D Model view (PyVista/VTK): tie points, dense cloud, mesh (shaded / coloured / textured), cameras,
markers, region box editing, rectangle + free-form selection, point picking and measurement, and a
draggable section (cross-section) plane."""
import os
import numpy as np

os.environ.setdefault("QT_API", "pyside6")
import pyvista as pv                                   # noqa: E402
import vtk                                             # noqa: E402
from pyvistaqt import QtInteractor                     # noqa: E402
from PySide6.QtCore import Qt, QEvent, QRect, QPoint, QSize, Signal   # noqa: E402
from PySide6.QtWidgets import QWidget, QVBoxLayout       # noqa: E402

from .. import edit                                    # noqa: E402
from ..io import read_ply                              # noqa: E402

DISPLAY_MODES = ["Tie points", "Point cloud", "Mesh (shaded)", "Mesh (colours)", "Mesh (textured)"]

CLIP_ACTORS = ("tie", "dense", "mesh", "sel")    # layers cut by the section plane


class ModelView(QWidget):
    picked = Signal(object)            # np.array(3) world(internal) point, emitted in pick/measure modes
    selection_changed = Signal(str, int)
    region_changed = Signal(object)    # region dict
    camera_clicked = Signal(int)
    section_changed = Signal(object)   # dict(offset, width, height) or None when the section is off

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        lay.addWidget(self.plotter.interactor)
        self.plotter.set_background("#30343c", top="#59606e")
        self.plotter.enable_trackball_style()
        self.iw = self.plotter.interactor
        self.mode = "navigate"          # navigate | rect | lasso | pick | measure
        self.select_mode = "replace"
        self.target = "mesh"
        self.display = "Mesh (textured)"
        self.show_cameras = True
        self.show_region = True
        self.show_markers = True
        self.chunk = None
        self.data = {}
        self.sel = {}
        self._press = None
        self._lasso = []
        self._lasso_actor = None
        self._box = None
        self.measure_pts = []
        self._sec = None                # section plane: dict(origin, normal, mode, thickness)
        self._sec_widget = None
        self._sec_parallel = False
        from .view_cube import ViewCube
        self.view_cube = ViewCube(self.plotter, self._model_frame)   # orientation cube, top-right corner
        self._cube_press = None
        self.iw.setMouseTracking(True)
        self.iw.installEventFilter(self)

    # ------------------------------------------------------------------ data
    def set_chunk(self, chunk, reset_camera=False):
        self.chunk = chunk
        self.data, self.sel = {}, {}
        sec = self._sec is not None
        if sec:
            self._remove_section_widget()
        self.reload(reset_camera=reset_camera)
        if sec and chunk is not None:
            self._section_widget(); self.plotter.render()

    def _load(self, layer):
        ch = self.chunk
        if ch is None:
            return None
        if layer in self.data:
            return self.data[layer]
        d = None
        try:
            if layer == "tie":
                sp = ch.load_sparse()
                if sp is not None:
                    d = dict(P=sp["points"], C=sp["colors"])
            elif layer == "dense":
                p = os.path.join(ch.dir, "point_cloud.ply")
                if os.path.exists(p):
                    from ..io import read_ply_sampled
                    r = read_ply_sampled(p, 6_000_000)        # huge clouds: every k-th point for display
                    d = dict(P=r["verts"], C=r.get("colors"), stride=r.get("stride", 1))
            elif layer == "mesh":
                p = os.path.join(ch.dir, "mesh.ply")
                if os.path.exists(p):
                    r = read_ply(p)
                    d = dict(V=r["verts"], F=r["faces"], C=r.get("colors"))
                    d["cen"] = r["verts"][r["faces"]].mean(1)
                    uvp = os.path.join(ch.dir, "model", "uv.npz")
                    tex = os.path.join(ch.dir, "model", "model_texture.jpg")
                    if os.path.exists(uvp) and os.path.exists(tex):
                        u = np.load(uvp)
                        if len(u["face_uv"]) == len(d["F"]):
                            d["uv"], d["face_uv"], d["tex"] = u["uv"], u["face_uv"], tex
        except Exception as e:
            print("load", layer, e)
        self.data[layer] = d
        return d

    def invalidate(self, *layers):
        for l in layers or list(self.data):
            self.data.pop(l, None); self.sel.pop(l, None)

    # ------------------------------------------------------------------ drawing
    def reload(self, reset_camera=False):
        pl = self.plotter
        for name in ("tie", "dense", "mesh", "sel", "cams", "cam_sel", "region", "markers", "measure",
                     "section_profile"):
            pl.remove_actor(name, render=False)
        ch = self.chunk
        if ch is None:
            pl.render(); return
        mode = self.display
        if mode == "Tie points":
            d = self._load("tie")
            if d:
                pl.add_points(pv.PolyData(np.asarray(d["P"], np.float32)), scalars=d["C"], rgb=True, point_size=3,
                              name="tie", reset_camera=False)
            self.target = "tie"
        elif mode == "Point cloud":
            d = self._load("dense")
            if d:
                step = max(1, len(d["P"]) // 4_000_000)
                pts = pv.PolyData(np.asarray(d["P"][::step], np.float32))
                kw = dict(scalars=d["C"][::step], rgb=True) if d.get("C") is not None else dict(color="#ddd")
                pl.add_points(pts, point_size=2, name="dense", reset_camera=False, **kw)
            self.target = "dense"
        else:
            d = self._load("mesh")
            if d:
                faces = np.hstack([np.full((len(d["F"]), 1), 3), d["F"]]).ravel()
                if mode == "Mesh (textured)" and "uv" in d:
                    cu = d["uv"][d["face_uv"].ravel()]
                    q = np.round(cu * 2 ** 20).astype(np.int64)
                    key = np.stack([d["F"].ravel().astype(np.int64), q[:, 0], q[:, 1]], 1)
                    uniq, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
                    m = pv.PolyData(d["V"][uniq[:, 0]].astype(np.float32),
                                    np.hstack([np.full((len(d["F"]), 1), 3), inv.reshape(-1, 3)]).ravel())
                    tc = cu[first].astype(np.float32)
                    try:
                        m.active_texture_coordinates = tc
                    except AttributeError:
                        m.t_coords = tc
                    pl.add_mesh(m, texture=pv.read_texture(d["tex"]), name="mesh", lighting=False,
                                reset_camera=False)
                else:
                    m = pv.PolyData(d["V"].astype(np.float32), faces)
                    if mode == "Mesh (colours)" and d.get("C") is not None:
                        m["rgb"] = d["C"]
                        pl.add_mesh(m, scalars="rgb", rgb=True, name="mesh", lighting=False, reset_camera=False)
                    else:
                        pl.add_mesh(m, color="#d9d4c7", name="mesh", smooth_shading=False, specular=0.15,
                                    reset_camera=False)
            self.target = "mesh"
        self._draw_selection()
        if self.show_cameras:
            self._draw_cameras()
        if self.show_region and ch.region and self._box is None:
            self._draw_region()
        if self.show_markers:
            self._draw_markers()
        if self._sec is not None:
            self._apply_section(); self._draw_section_profile()
        if reset_camera:
            self.reset_view()
        pl.render()

    def scene_extent(self):
        if self.chunk is not None and self.chunk.region:
            return float(np.linalg.norm(self.chunk.region["size"]))
        return 1.0

    def _draw_cameras(self, highlight=None):
        ch = self.chunk
        al = ch.aligned_cameras()
        if not al:
            return
        from .. import camera as cm
        s = self.scene_extent() * 0.02
        pts, lines = [], []
        for i in al:
            c = ch.cameras[i]; sen = ch.sensors[c.sensor]
            R = cm.rodrigues_to_R(c.rvec)[0]; C = -R.T @ c.tvec
            f = sen.intr[0]; hw, hh = sen.width / 2 / f, sen.height / 2 / f
            corners = [C + s * (R[2] + sx * hw * R[0] + sy * hh * R[1]) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            b = len(pts)
            pts += [C] + corners
            for k in range(4):
                lines += [2, b, b + 1 + k, 2, b + 1 + k, b + 1 + (k + 1) % 4]
        poly = pv.PolyData(np.array(pts, np.float32), lines=np.array(lines))
        self.plotter.add_mesh(poly, color="#4aa3ff", line_width=1, name="cams", reset_camera=False, pickable=False)
        if highlight is not None and ch.cameras[highlight].aligned:
            k = al.index(highlight)
            sub = poly.extract_cells(range(k * 8, k * 8 + 8))
            self.plotter.add_mesh(sub, color="#ffcc33", line_width=3, name="cam_sel", reset_camera=False, pickable=False)

    def highlight_camera(self, i):
        self.plotter.remove_actor("cam_sel", render=False)
        if self.show_cameras and self.chunk is not None:
            self._draw_cameras(highlight=i)
        self.plotter.render()

    def _draw_region(self):
        cor = edit.region_corners(self.chunk.region)
        idx = [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 7), (6, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        lines = np.array([[2, a, b] for a, b in idx]).ravel()
        self.plotter.add_mesh(pv.PolyData(cor.astype(np.float32), lines=lines), color="#ff9f1a", line_width=2,
                              name="region", reset_camera=False, pickable=False)

    def _draw_markers(self):
        ms = [m for m in (self.chunk.markers or []) if m.get("position") is not None]
        if not ms:
            return
        P = np.array([m["position"] for m in ms], np.float32)
        kw = dict(point_size=12, font_size=13, point_color="#3dff6e", text_color="white", shape_opacity=0.35,
                  always_visible=True, name="markers", render_points_as_spheres=True)
        try:
            self.plotter.add_point_labels(P, [m["label"] for m in ms], reset_camera=False, **kw)
        except TypeError:
            self.plotter.add_point_labels(P, [m["label"] for m in ms], **kw)

    def reset_view(self):
        ch = self.chunk
        if ch is None or not ch.region:
            self.plotter.reset_camera(); return
        c = np.array(ch.region["center"]); R = np.array(ch.region["R"]); e = self.scene_extent()
        self.plotter.camera.focal_point = tuple(c)
        self.plotter.camera.position = tuple(c - R[1] * 0.9 * e + R[2] * 0.7 * e)
        self.plotter.camera.up = tuple(R[2])
        self.plotter.reset_camera_clipping_range()
        self.plotter.render()

    def _model_frame(self):
        """Model axes (rows X, Y, Z-up) in world coordinates: the region's frame, as Front/Top/Side use."""
        ch = self.chunk
        if ch is not None and ch.region and ch.region.get("R") is not None:
            return np.array(ch.region["R"], float)
        return None

    def _display_xy(self, pos):
        """Qt widget position -> VTK display pixels (origin bottom-left, physical pixels on HiDPI screens)."""
        r = self.iw.devicePixelRatioF()
        return pos.x() * r, (self.iw.height() - pos.y()) * r - 1

    def _cube_event(self, ev, t):
        """Clicks on the view cube, in any mode. True = handled (the trackball never sees them)."""
        vc = getattr(self, "view_cube", None)
        if vc is None:
            return False
        if t == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            p = ev.position().toPoint()
            if vc.contains(*self._display_xy(p)):
                self._cube_press = p
                return True
            return False
        if t == QEvent.MouseMove:
            if self._cube_press is not None:
                return True
            if not ev.buttons():                       # hover: hand over the cube
                over = vc.hit(*self._display_xy(ev.position().toPoint())) is not None
                if over != getattr(self, "_cube_hover", False):
                    self._cube_hover = over
                    if over:
                        self.iw.setCursor(Qt.PointingHandCursor)
                    else:
                        self.iw.unsetCursor()
            return False
        if t == QEvent.MouseButtonRelease and ev.button() == Qt.LeftButton and self._cube_press is not None:
            p = ev.position().toPoint()
            moved = (p - self._cube_press).manhattanLength()
            self._cube_press = None
            if moved <= 6:
                vc.click(*self._display_xy(p))
            return True
        return False

    def set_view_cube(self, on):
        self.view_cube.set_visible(on)

    def view_from(self, axis):
        ch = self.chunk
        if ch is None or not ch.region:
            return
        c = np.array(ch.region["center"]); R = np.array(ch.region["R"]); e = self.scene_extent()
        if axis == "top":
            pos, up = c + R[2] * 1.3 * e, R[1]
        elif axis == "front":
            pos, up = c - R[1] * 1.3 * e, R[2]
        else:
            pos, up = c + R[0] * 1.3 * e, R[2]
        self.plotter.camera.focal_point = tuple(c); self.plotter.camera.position = tuple(pos)
        self.plotter.camera.up = tuple(up); self.plotter.reset_camera_clipping_range(); self.plotter.render()

    # ------------------------------------------------------------------ selection
    def _target_points(self):
        if self.target == "mesh":
            d = self._load("mesh")
            return None if d is None else d["cen"]
        d = self._load(self.target)
        return None if d is None else d["P"]

    def _composite_matrix(self):
        w, h = self.iw.width(), self.iw.height()
        cam = self.plotter.renderer.GetActiveCamera()
        m = cam.GetCompositeProjectionTransformMatrix(w / max(h, 1), -1, 1)
        return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)]), w, h

    def select_polygon(self, poly):
        X = self._target_points()
        if X is None:
            return
        M, w, h = self._composite_matrix()
        new = edit.select_in_polygon(X, M, w, h, poly)
        self.sel[self.target] = edit.combine(self.sel.get(self.target), new, self.select_mode)
        self._draw_selection(); self.plotter.render()
        self.selection_changed.emit(self.target, int(self.sel[self.target].sum()))

    def set_selection(self, layer, mask):
        self.sel[layer] = mask
        self._draw_selection(); self.plotter.render()
        self.selection_changed.emit(layer, int(mask.sum()) if mask is not None else 0)

    def clear_selection(self):
        self.sel = {}
        self.plotter.remove_actor("sel", render=False)
        self.plotter.render()
        self.selection_changed.emit(self.target, 0)

    def _draw_selection(self):
        self.plotter.remove_actor("sel", render=False)
        m = self.sel.get(self.target)
        if m is None or not m.any():
            return
        if self.target == "mesh":
            d = self._load("mesh")
            F = d["F"][m]
            used = np.unique(F); remap = -np.ones(len(d["V"]), int); remap[used] = np.arange(len(used))
            poly = pv.PolyData(d["V"][used].astype(np.float32),
                               np.hstack([np.full((len(F), 1), 3), remap[F]]).ravel())
            self.plotter.add_mesh(poly, color="#ff3355", opacity=0.75, name="sel", reset_camera=False, pickable=False)
        else:
            d = self._load(self.target)
            P = d["P"][m]
            if len(P) > 2_000_000:
                P = P[:: len(P) // 2_000_000]
            self.plotter.add_points(pv.PolyData(np.asarray(P, np.float32)), color="#ff3355", point_size=4,
                                    name="sel", reset_camera=False, pickable=False)

    def selection(self):
        return self.target, self.sel.get(self.target)

    # ------------------------------------------------------------------ region editing
    def edit_region(self, on):
        """Box widget placed on the unit cube, then transformed onto the region; the widget's own
        transform (unit cube -> current box) is read back when editing ends."""
        pl = self.plotter
        if on and self.chunk is not None and self.chunk.region:
            pl.remove_actor("region", render=False)
            self._box = pl.add_box_widget(lambda *a: None, bounds=(-0.5, 0.5, -0.5, 0.5, -0.5, 0.5), factor=1.0,
                                          rotation_enabled=True, pass_widget=True, color="#ff9f1a",
                                          outline_translation=True)
            t = vtk.vtkTransform(); t.SetMatrix(edit.region_matrix(self.chunk.region).ravel().tolist())
            self._box.SetTransform(t)
            pl.render()
        elif not on and self._box is not None:
            t = vtk.vtkTransform(); self._box.GetTransform(t)
            mm = t.GetMatrix()
            M = np.array([[mm.GetElement(i, j) for j in range(4)] for i in range(4)])
            pl.clear_box_widgets()
            self._box = None
            reg = edit.region_from_matrix(M)
            if self.chunk is not None and min(reg["size"]) > 1e-9:
                self.chunk.region = reg
                self.region_changed.emit(reg)
            if self.show_region and self.chunk is not None:
                self._draw_region()
            pl.render()

    # ------------------------------------------------------------------ section plane
    def section_active(self):
        return self._sec is not None

    def _scene_bounds(self):
        ch = self.chunk
        if ch is not None and ch.region:
            c = edit.region_corners(ch.region)
            lo, hi = c.min(0), c.max(0)
        else:
            b = self.plotter.bounds
            lo, hi = np.array(b[0::2], float), np.array(b[1::2], float)
        return lo, hi

    def set_section(self, on):
        """Section plane: everything on the far side of the plane (against its arrow) is hidden, so you see
        the model cut open; the cut outline is drawn in yellow. Drag the plane to slide it along its normal,
        drag the arrow to tilt it, drag the centre ball to move it freely."""
        pl = self.plotter
        if on and self._sec is None and self.chunk is not None:
            lo, hi = self._scene_bounds()
            R = self._model_frame()
            o = np.array(self.chunk.region["center"], float) if self.chunk.region else (lo + hi) / 2
            n = np.array(R[0] if R is not None else (1.0, 0, 0), float)
            self._sec = dict(origin=o, normal=n / np.linalg.norm(n), mode="clip",
                             thickness=max(self.scene_extent() * 0.01, 1e-9))
            self._section_widget()
            self._apply_section(); self._draw_section_profile(); pl.render()
        elif not on and self._sec is not None:
            self._remove_section_widget()
            self._sec = None
            self._apply_section()
            pl.remove_actor("section_profile", render=False)
            if self._sec_parallel:
                pl.disable_parallel_projection(); self._sec_parallel = False
            self.section_changed.emit(None)
            pl.render()

    def _section_widget(self):
        s = self._sec
        lo, hi = self._scene_bounds()
        w = vtk.vtkImplicitPlaneWidget()
        w.SetInteractor(self.plotter.iren.interactor)
        w.SetDefaultRenderer(self.plotter.renderer); w.SetCurrentRenderer(self.plotter.renderer)
        w.SetPlaceFactor(1.2)
        w.PlaceWidget([lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]])
        w.SetOrigin(*s["origin"]); w.SetNormal(*s["normal"])
        w.OutlineTranslationOff(); w.ScaleEnabledOff(); w.TubingOff()
        w.GetOutlineProperty().SetOpacity(0.0)
        w.SetDrawPlane(True)
        for prop, op in ((w.GetPlaneProperty(), 0.06), (w.GetSelectedPlaneProperty(), 0.14)):
            prop.SetColor(1.0, 0.85, 0.2); prop.SetOpacity(op)
        w.GetEdgesProperty().SetColor(1.0, 0.85, 0.2)
        w.GetNormalProperty().SetColor(1.0, 0.85, 0.2)
        w.AddObserver(vtk.vtkCommand.InteractionEvent, self._on_section_drag)
        w.AddObserver(vtk.vtkCommand.EndInteractionEvent, self._on_section_release)
        w.On()
        self._sec_widget = w

    def _remove_section_widget(self):
        if self._sec_widget is not None:
            self._sec_widget.Off(); self._sec_widget.SetInteractor(None)
            self._sec_widget = None

    def _read_widget(self):
        p = vtk.vtkPlane(); self._sec_widget.GetPlane(p)
        n = np.array(p.GetNormal(), float)
        self._sec["origin"] = np.array(p.GetOrigin(), float)
        self._sec["normal"] = n / max(np.linalg.norm(n), 1e-12)

    def _live_profile(self):
        """Small models get the outline recomputed while dragging; big ones only when the mouse is released."""
        d = self.data.get(self.target)
        if not d:
            return False
        return (len(d["F"]) if self.target == "mesh" else len(d["P"])) <= 400_000

    def _on_section_drag(self, w, ev):
        if self._sec is None:
            return
        self._read_widget(); self._apply_section()
        if self._live_profile():
            self._draw_section_profile()
        else:
            a = self.plotter.actors.get("section_profile")
            if a is not None:
                a.SetVisibility(False)

    def _on_section_release(self, w, ev):
        if self._sec is None:
            return
        self._read_widget(); self._apply_section(); self._draw_section_profile(); self.plotter.render()

    @staticmethod
    def _vplane(o, n):
        p = vtk.vtkPlane(); p.SetOrigin(*o); p.SetNormal(*n)
        return p

    def _apply_section(self):
        """GPU clipping planes on the model actors (instant, also for textured meshes and huge clouds).
        clip = keep the side the arrow points to; slab = keep only a slice of the given thickness."""
        s = self._sec
        planes = []
        if s is not None:
            o, n = s["origin"], s["normal"]
            if s["mode"] == "slab":
                h = s["thickness"] / 2
                planes = [self._vplane(o - n * h, n), self._vplane(o + n * h, -n)]
            else:
                planes = [self._vplane(o, n)]
        for name in CLIP_ACTORS:
            a = self.plotter.actors.get(name)
            if a is None:
                continue
            m = a.GetMapper(); m.RemoveAllClippingPlanes()
            for p in planes:
                m.AddClippingPlane(p)

    def _section_poly(self, d):
        if "_poly" not in d:
            d["_poly"] = pv.PolyData(d["V"].astype(np.float32),
                                     np.hstack([np.full((len(d["F"]), 1), 3), d["F"]]).ravel())
        return d["_poly"]

    def section_profile(self):
        """Points of the current cut: (N,3) array (outline vertices for a mesh, the points within the slice
        thickness for a cloud), or None."""
        s = self._sec
        if s is None:
            return None, None
        o, n = s["origin"], s["normal"]
        if self.target == "mesh":
            d = self._load("mesh")
            if not d:
                return None, None
            cut = self._section_poly(d).slice(normal=tuple(n), origin=tuple(o), generate_triangles=False)
            return (cut if cut.n_points else None), "lines"
        d = self._load(self.target)
        if not d:
            return None, None
        P = d["P"]
        m = np.abs((P - o) @ n) <= s["thickness"] / 2
        return (P[m] if m.any() else None), "points"

    def _plane_axes(self):
        n = self._sec["normal"]
        R = self._model_frame()
        cands = list(R[::-1]) if R is not None else [np.array([0, 0, 1.0]), np.array([0, 1.0, 0])]
        up = max(cands, key=lambda a: 1 - abs(float(np.dot(a, n))))     # model axis most in-plane
        v = up - n * np.dot(up, n); v /= np.linalg.norm(v)
        u = np.cross(v, n)
        return u, v

    def _draw_section_profile(self):
        pl = self.plotter
        pl.remove_actor("section_profile", render=False)
        s = self._sec
        if s is None:
            return
        prof, kind = self.section_profile()
        info = dict(offset=None, width=None, height=None, origin=s["origin"], normal=s["normal"])
        if self.chunk is not None and self.chunk.region:
            info["offset"] = float(np.dot(s["origin"] - np.array(self.chunk.region["center"]), s["normal"]))
        if prof is not None:
            if kind == "lines":
                a = pl.add_mesh(prof, color="#ffe14d", line_width=3, name="section_profile", pickable=False,
                                reset_camera=False, lighting=False)
                P = np.asarray(prof.points)
            else:
                P = prof
                show = P[:: max(1, len(P) // 1_000_000)]
                a = pl.add_points(pv.PolyData(np.asarray(show, np.float32)), color="#ffe14d", point_size=3,
                                  name="section_profile", pickable=False, reset_camera=False)
            # keep the outline on top of the surfaces it lies on
            mp = a.GetMapper()
            mp.SetResolveCoincidentTopologyToPolygonOffset()
            mp.SetRelativeCoincidentTopologyLineOffsetParameters(-2, -2)
            mp.SetRelativeCoincidentTopologyPointOffsetParameter(-2)
            u, v = self._plane_axes()
            pu, pv_ = P @ u, P @ v
            info["width"] = float(pu.max() - pu.min()); info["height"] = float(pv_.max() - pv_.min())
        self.section_changed.emit(info)

    def _sync_section(self):
        s = self._sec
        if self._sec_widget is not None:
            self._sec_widget.SetNormal(*s["normal"]); self._sec_widget.SetOrigin(*s["origin"])
            self._read_widget()            # the widget keeps the origin inside its box
        self._apply_section(); self._draw_section_profile(); self.plotter.render()

    def section_align(self, axis):
        """Plane perpendicular to the model's X / Y / Z axis (region frame), through its current origin."""
        if self._sec is None:
            self.set_section(True)
        if self._sec is None:
            return
        R = self._model_frame()
        if R is None:
            R = np.eye(3)
        n = np.array(R["xyz".index(axis)], float)
        if np.dot(n, self._sec["normal"]) < 0:      # same axis again: keep the flipped side
            n = -n
        self._sec["normal"] = n / np.linalg.norm(n)
        self._sync_section()

    def section_flip(self):
        if self._sec is not None:
            self._sec["normal"] = -self._sec["normal"]; self._sync_section()

    def section_step(self, k):
        """Slide the plane along its normal by k steps (one step = the slice thickness)."""
        if self._sec is not None:
            self._sec["origin"] = self._sec["origin"] + self._sec["normal"] * self._sec["thickness"] * k
            self._sync_section()

    def section_set_mode(self, mode):
        if self._sec is not None:
            self._sec["mode"] = mode; self._sync_section()

    def section_set_thickness(self, t):
        if self._sec is not None and t > 0:
            self._sec["thickness"] = float(t); self._sync_section()

    def section_look(self):
        """Look straight at the cut face (orthographic), like a drawing's section view."""
        s = self._sec
        if s is None:
            return
        o, n = s["origin"], s["normal"]
        e = self.scene_extent()
        u, v = self._plane_axes()
        c, half_w, half_h = o, 0.5 * e, 0.5 * e
        prof, kind = self.section_profile()
        if prof is not None:                       # frame the cut itself, not the whole region
            P = np.asarray(prof.points if kind == "lines" else prof, float)
            pu, pv_ = (P - o) @ u, (P - o) @ v
            c = o + u * (pu.max() + pu.min()) / 2 + v * (pv_.max() + pv_.min()) / 2
            half_w, half_h = max((pu.max() - pu.min()) / 2, 1e-6), max((pv_.max() - pv_.min()) / 2, 1e-6)
        aspect = self.iw.width() / max(self.iw.height(), 1)
        cam = self.plotter.camera
        cam.focal_point = tuple(c); cam.position = tuple(c - n * 1.5 * e); cam.up = tuple(v)
        self.plotter.enable_parallel_projection(); self._sec_parallel = True
        cam.parallel_scale = 1.1 * max(half_h, half_w / aspect)
        self.plotter.reset_camera_clipping_range(); self.plotter.render()

    # ------------------------------------------------------------------ picking / measuring
    def pick_at(self, x, y):
        dpr = self.iw.devicePixelRatioF()
        h = self.iw.height()
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.003)
        if picker.Pick(x * dpr, (h - y) * dpr, 0, self.plotter.renderer) and picker.GetCellId() >= 0:
            return np.array(picker.GetPickPosition())
        return None

    def draw_measure(self, pts):
        self.plotter.remove_actor("measure", render=False)
        if len(pts) >= 1:
            P = np.array(pts, np.float32)
            poly = pv.PolyData(P, lines=np.array([2, 0, 1]) if len(P) == 2 else None)
            self.plotter.add_mesh(poly, color="#ffe066", line_width=3, point_size=10, render_points_as_spheres=True,
                                  name="measure", reset_camera=False, pickable=False)
        self.plotter.render()

    # ------------------------------------------------------------------ mouse handling
    def set_mode(self, mode):
        self.mode = mode
        self.iw.setCursor(Qt.CrossCursor if mode != "navigate" else Qt.ArrowCursor)

    def _lasso_draw(self):
        ren = self.plotter.renderer
        if self._lasso_actor is not None:
            ren.RemoveViewProp(self._lasso_actor); self._lasso_actor = None
        if len(self._lasso) < 2:
            self.plotter.render(); return
        dpr = self.iw.devicePixelRatioF(); h = self.iw.height()
        pts = vtk.vtkPoints()
        for x, y in self._lasso:
            pts.InsertNextPoint(x * dpr, (h - y) * dpr, 0)
        line = vtk.vtkCellArray(); line.InsertNextCell(len(self._lasso) + 1)
        for k in range(len(self._lasso)):
            line.InsertCellPoint(k)
        line.InsertCellPoint(0)
        pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetLines(line)
        mp = vtk.vtkPolyDataMapper2D(); mp.SetInputData(pd)
        act = vtk.vtkActor2D(); act.SetMapper(mp)
        act.GetProperty().SetColor(1, 0.85, 0.2); act.GetProperty().SetLineWidth(2)
        ren.AddViewProp(act); self._lasso_actor = act
        self.plotter.render()

    def eventFilter(self, obj, ev):
        if obj is not getattr(self, "iw", None):
            return False
        t = ev.type()
        if t in (QEvent.MouseButtonPress, QEvent.MouseMove, QEvent.MouseButtonRelease) and self._cube_event(ev, t):
            return True
        if getattr(self, "mode", "navigate") == "navigate":
            return False
        if t == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            p = ev.position().toPoint()
            mods = ev.modifiers()
            self.select_mode = "add" if mods & Qt.ShiftModifier else ("subtract" if mods & Qt.ControlModifier else "replace")
            if self.mode == "rect":
                self._press = p
            elif self.mode == "lasso":
                self._lasso = [(p.x(), p.y())]
            elif self.mode in ("pick", "measure"):
                X = self.pick_at(p.x(), p.y())
                if X is not None:
                    self.picked.emit(X)
            return True
        if t == QEvent.MouseMove and ev.buttons() & Qt.LeftButton:
            p = ev.position().toPoint()
            if self.mode == "rect" and self._press is not None:
                a = self._press
                self._lasso = [(a.x(), a.y()), (p.x(), a.y()), (p.x(), p.y()), (a.x(), p.y())]
                self._lasso_draw()
            elif self.mode == "lasso":
                if not self._lasso or abs(self._lasso[-1][0] - p.x()) + abs(self._lasso[-1][1] - p.y()) > 3:
                    self._lasso.append((p.x(), p.y()))
                    self._lasso_draw()
            return True
        if t == QEvent.MouseButtonRelease and ev.button() == Qt.LeftButton:
            if self.mode == "rect" and self._press is not None:
                poly = self._lasso; self._lasso = []; self._lasso_draw(); self._press = None
                xs = [q[0] for q in poly]; ys = [q[1] for q in poly]
                if poly and max(xs) - min(xs) > 2 and max(ys) - min(ys) > 2:
                    self.select_polygon(poly)
                elif self.select_mode == "replace":
                    self.clear_selection()
            elif self.mode == "lasso":
                poly = self._lasso; self._lasso = []; self._lasso_draw()
                if len(poly) > 2:
                    self.select_polygon(poly)
            return True
        return False

    def close(self):
        self._remove_section_widget()
        try:
            self.plotter.close()
        except Exception:
            pass
