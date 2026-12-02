"""
Interactive target model editor — drag compartments, draw rate arrows.

Usage
-----
    dlg = ModelEditorDialog(parent, initial=(n, connections, pumped))
    if dlg.exec():
        n, connections, pumped = dlg.get_model()
    # n            : number of compartments (excl. ground state)
    # connections  : list of (from_id, to_id) rate arrows (EDITOR convention)
    # pumped       : list of compartment ids that are initially populated

Compartment IDs:
    0 … n-1  : compartments
    -1       : ground state (sink)

The editor speaks (from_id, to_id) with -1 for the ground state; lite's
TargetModel speaks (to, from) with a self-pair (a, a) for decay to the
ground state. editor_to_model_pairs / model_to_editor_pairs convert between
the two, and connections_to_text writes the canonical '1>2, 2>G' text form.

Part of Multi-Matrix Global Analysis (MIT-licensed).  Trimmed port of the
full project's interactive editor, without kept spectra, anharmonic marks or
saved presets.
"""

import logging
import math
from PySide6.QtWidgets import (
    QApplication, QDialog, QVBoxLayout, QHBoxLayout, QToolBar, QGraphicsView,
    QGraphicsScene, QGraphicsRectItem, QGraphicsPathItem, QGraphicsTextItem,
    QGraphicsItem, QDialogButtonBox, QInputDialog, QMenu, QLabel, QComboBox,
    QPushButton, QMessageBox,
)
from PySide6.QtCore import Qt, QPointF, QSize, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QPen, QBrush, QPainterPath, QFont,
    QPainter, QPalette, QTransform, QPainterPathStroker,
)

from gui._utils import resize_to_screen

try:
    import qtawesome as qta
except Exception:
    qta = None

# ── connection conventions ────────────────────────────────────────────

def editor_to_model_pairs(conns) -> list:
    """Editor pairs -> TargetModel pairs.

    Editor: (from_id, to_id), 0-based, to_id == -1 for the ground state.
    Model : (to, from), 0-based, a self-pair (a, a) for decay of a to the
    ground state (see TargetModel._tau_key / _build_K). So
    (f, t) -> (t, f), and (f, -1) -> (f, f).
    """
    return [(f, f) if t == -1 else (t, f) for (f, t) in conns]


def model_to_editor_pairs(conns) -> list:
    """TargetModel pairs -> editor pairs; the inverse of
    editor_to_model_pairs.

    Model : (i, j) = transfer j -> i, a self-pair (i, i) = decay to ground.
    Editor: (from_id, to_id) with -1 for ground, so
    (i, j) -> (j, i), and (i, i) -> (i, -1).
    """
    return [(j, -1) if i == j else (j, i) for (i, j) in conns]


def connections_to_text(conns) -> str:
    """MODEL-convention pairs (to, from) -> lite's canonical text form.

    1-based, ground written 'G': [(1, 0), (2, 1), (2, 2)] -> '1>2, 2>3, 3>G'.
    FitDialog._parse_connections reads this back to exactly the same pairs,
    so the text line stays a faithful provenance record of the drawn scheme.
    """
    parts = []
    for (i, j) in conns:
        parts.append(f'{j + 1}>G' if i == j else f'{j + 1}>{i + 1}')
    return ', '.join(parts)


# ── colour palette ────────────────────────────────────────────────────
# One hue per compartment id. Boxes are drawn with a SOFT tint of the hue
# (blended into the theme surface) and the hue itself as the border, so the
# number stays readable in the theme's text colour in light and dark.
_COMPARTMENT_COLORS = [
    ('#2d2d2d', '#ffffff'),  # 0  dark
    ('#cc2222', '#ffffff'),  # 1  red
    ('#22aa22', '#000000'),  # 2  green
    ('#1155cc', '#ffffff'),  # 3  blue
    ('#aa22aa', '#ffffff'),  # 4  magenta
    ('#cc8800', '#000000'),  # 5  orange
    ('#22aaaa', '#000000'),  # 6  cyan
    ('#888800', '#ffffff'),  # 7  olive
]
_ARROW_COLOR = QColor('#1a8a1a')          # rate-arrow default (see _tk below)
_PUMP_COLOR  = QColor('#2255cc')          # excitation arrow / pumped border
_ARROW_W     = 2.8
_PUMP_W      = 3.4
_BOX_W, _BOX_H = 76, 42
_GND_W,  _GND_H = 132, 34
_HEAD_LEN        = 16     # arrowhead length along the arrow
_HEAD_HALF_W     = 7.0    # arrowhead half-width
_HEAD_GAP        = 3.0    # tip stops this far short of the target box edge
_PARALLEL_OFF    = 6.0    # A->B and B->A are drawn this far apart


def _tk() -> dict:
    """Live palette tokens — read at paint time so a change of the
    application palette is honoured without rebuilding the scene. Text,
    surface and mute follow QApplication.palette(); accent, danger and
    success are fixed hues that read on both light and dark surfaces."""
    pal = QApplication.palette()
    return {
        'text': pal.color(QPalette.WindowText).name(),
        'surface': pal.color(QPalette.Base).name(),
        'mute': pal.color(QPalette.Mid).name(),
        'accent': '#2f7fd6',
        'danger': '#d23b3b',
        'success': '#1a8a1a',
    }


def _mix(a: QColor, b: QColor, t: float) -> QColor:
    """a*(1-t) + b*t, channel-wise."""
    return QColor(int(a.red() * (1 - t) + b.red() * t),
                  int(a.green() * (1 - t) + b.green() * t),
                  int(a.blue() * (1 - t) + b.blue() * t))


def _icon(name: str):
    """qtawesome icon in the theme text colour, or None when unavailable."""
    if qta is None:
        return None
    try:
        return qta.icon(name, color=_tk()['text'])
    except Exception:
        return None


def _edge_point(centre: QPointF, rect_w: float, rect_h: float,
                ux: float, uy: float) -> QPointF:
    """Where a ray leaving *centre* along (ux, uy) crosses the box edge."""
    tx = (rect_w / 2) / abs(ux) if abs(ux) > 1e-9 else float('inf')
    ty = (rect_h / 2) / abs(uy) if abs(uy) > 1e-9 else float('inf')
    t = min(tx, ty)
    return QPointF(centre.x() + ux * t, centre.y() + uy * t)


def _arrow_geometry(src_c: QPointF, src_wh, dst_c: QPointF, dst_wh,
                    offset: float = 0.0):
    """Geometry of one rate arrow, boxes treated as rectangles.

    Returns (path, tip, (ux, uy)) or None when the centres coincide. The line
    starts on the source box edge and the filled head's TIP sits just short of
    the target edge (so the head is never hidden under the box); the shaft
    ends inside the head so no stub shows through. *offset* shifts the whole
    arrow sideways so A->B and B->A do not lie on top of each other."""
    dx, dy = dst_c.x() - src_c.x(), dst_c.y() - src_c.y()
    length = math.hypot(dx, dy)
    if length < 1:
        return None
    ux, uy = dx / length, dy / length
    nx, ny = -uy, ux
    s = _edge_point(src_c, src_wh[0], src_wh[1], ux, uy)
    e = _edge_point(dst_c, dst_wh[0], dst_wh[1], -ux, -uy)
    s = QPointF(s.x() + ux * _HEAD_GAP + nx * offset,
                s.y() + uy * _HEAD_GAP + ny * offset)
    tip = QPointF(e.x() - ux * _HEAD_GAP + nx * offset,
                  e.y() - uy * _HEAD_GAP + ny * offset)
    if math.hypot(tip.x() - s.x(), tip.y() - s.y()) < _HEAD_LEN + 2:
        return None      # boxes nearly touching: nothing sensible to draw
    base = QPointF(tip.x() - ux * _HEAD_LEN, tip.y() - uy * _HEAD_LEN)
    path = QPainterPath()
    path.moveTo(s)
    path.lineTo(QPointF(base.x() + ux * 2, base.y() + uy * 2))
    path.moveTo(tip)
    path.lineTo(QPointF(base.x() + nx * _HEAD_HALF_W,
                        base.y() + ny * _HEAD_HALF_W))
    path.lineTo(QPointF(base.x() - nx * _HEAD_HALF_W,
                        base.y() - ny * _HEAD_HALF_W))
    path.closeSubpath()
    return path, tip, (ux, uy)


# ── Compartment node ──────────────────────────────────────────────────

class CompartmentNode(QGraphicsRectItem):
    def __init__(self, node_id: int, name: str, x: float, y: float,
                 is_ground: bool = False):
        w = _GND_W if is_ground else _BOX_W
        h = _GND_H if is_ground else _BOX_H
        super().__init__(0, 0, w, h)
        self.node_id   = node_id   # -1 = ground
        self.is_ground = is_ground
        self.pumped    = False      # initially excited?
        # The id this compartment had in the scheme the editor was OPENED with
        # (None for a box drawn since). node_id is renumbered when gaps are
        # compacted, so this lets a caller follow a compartment across the
        # edit - a freed id that a new box reuses is a different compartment.
        self.origin: int | None = None
        self._arrows: list['RateArrow'] = []
        self._base_name = name
        self._hover = False
        self._armed = False       # picked as the source of a rate being drawn
        self._label = QGraphicsTextItem(name, self)

        self._label.setFont(QFont('Segoe UI', 11, QFont.Bold))
        self._restyle()
        self._center_label()

        self.setPos(x, y)
        if not is_ground:
            self.setFlag(QGraphicsItem.ItemIsMovable)
            self.setFlag(QGraphicsItem.ItemIsSelectable)
        self.setFlag(QGraphicsItem.ItemSendsGeometryChanges)
        self.setAcceptHoverEvents(True)

    def _hue(self) -> QColor:
        idx = self.node_id % len(_COMPARTMENT_COLORS)
        return QColor(_COMPARTMENT_COLORS[idx][0])

    def _restyle(self):
        """Soft fill + hue border from the live theme tokens. Pen/brush are
        also kept in sync (paint() reads them) so nothing that inspects the
        item sees stale colours after a renumber."""
        t = _tk()
        surface, text = QColor(t['surface']), QColor(t['text'])
        if self.is_ground:
            fill = _mix(surface, QColor(t['mute']), 0.15)
            edge = QColor(t['mute'])
        else:
            hue = self._hue()
            fill = _mix(surface, hue, 0.20)
            # The id-0 hue is near-black: against a dark surface use the
            # border token instead so the outline never vanishes.
            edge = hue if abs(hue.lightness() - surface.lightness()) > 60 \
                else QColor(t['mute'])
        self.setBrush(QBrush(fill))
        self._edge = edge
        self._label.setDefaultTextColor(
            QColor(t['mute']) if self.is_ground else text)
        self._refresh_pen()

    def _center_label(self):
        br = self._label.boundingRect()
        r  = self.rect()
        # A long typed name widens the box rather than spilling over its edge.
        want = max(_GND_W if self.is_ground else _BOX_W, br.width() + 22)
        if abs(r.width() - want) > 0.5:
            self.setRect(0, 0, want, r.height())
            r = self.rect()
        self._label.setPos((r.width() - br.width()) / 2,
                           (r.height() - br.height()) / 2)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        t = _tk()
        r = self.rect().adjusted(1, 1, -1, -1)
        fill = self.brush().color()
        if self._hover and not self.is_ground:
            fill = _mix(fill, QColor(t['accent']), 0.12)
        pen = QPen(self.pen())
        radius = 10.0
        if self.isSelected() or self._armed:
            # Soft halo behind the box, then an accent border.
            halo = QColor(t['accent'])
            halo.setAlpha(70)
            painter.setPen(Qt.NoPen)
            painter.setBrush(halo)
            painter.drawRoundedRect(r.adjusted(-4, -4, 4, 4), radius + 4,
                                    radius + 4)
            pen = QPen(QColor(t['accent']), max(pen.widthF(), 2.6))
        elif self._hover and not self.is_ground:
            pen.setWidthF(pen.widthF() + 0.8)
        painter.setPen(pen)
        painter.setBrush(fill)
        painter.drawRoundedRect(r, radius, radius)

    def hoverEnterEvent(self, event):
        self._hover = True
        self.update()
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self._hover = False
        self.update()
        super().hoverLeaveEvent(event)

    def set_armed(self, armed: bool):
        self._armed = armed
        self.update()

    def set_name(self, name: str):
        self._base_name = name
        self._refresh_label()

    def name(self) -> str:
        """Base name, as typed — round-trips through rename/serialise."""
        return self._base_name

    def _refresh_label(self):
        self._label.setPlainText(self._base_name)
        self._center_label()

    def center(self) -> QPointF:
        r = self.rect()
        return self.scenePos() + QPointF(r.width() / 2, r.height() / 2)

    def set_pumped(self, pumped: bool):
        self.pumped = pumped
        self._refresh_pen()

    def set_node_id(self, node_id: int):
        """Renumber this compartment (gap compaction). The box colour is a
        function of the id, so it follows the new number."""
        self.node_id = node_id
        self._restyle()

    def _refresh_pen(self):
        if self.pumped:
            self.setPen(QPen(QColor(_tk()['accent']), 3.2))
        else:
            self.setPen(QPen(getattr(self, '_edge', QColor('#888')), 2.0))
        self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.ItemPositionHasChanged:
            for a in self._arrows:
                a.update_pos()
        return super().itemChange(change, value)

    def contextMenuEvent(self, event):
        if self.is_ground:
            return
        menu = QMenu()
        act_pump  = menu.addAction('Toggle initially pumped (blue border)')
        act_rename = menu.addAction('Rename…')
        chosen = menu.exec_(event.screenPos())
        if chosen == act_pump:
            scene = self.scene()
            if scene is not None and hasattr(scene, 'set_node_pumped'):
                scene.set_node_pumped(self, not self.pumped)
            else:
                self.set_pumped(not self.pumped)
        elif chosen == act_rename:
            text, ok = QInputDialog.getText(
                None, 'Rename', 'New name:', text=self.name()
            )
            if ok and text:
                self.set_name(text)
        event.accept()


# ── Rate arrow ────────────────────────────────────────────────────────

class _RateLabel(QGraphicsTextItem):
    """Short rate caption ('k1→2') on a small rounded background so it stays
    legible where it crosses other arrows. Knows its arrow, so clicking the
    caption in Delete mode removes that arrow."""

    def __init__(self, arrow: 'RateArrow'):
        super().__init__()
        self.arrow = arrow
        self.setFont(QFont('Segoe UI', 9, QFont.DemiBold))
        self.setDefaultTextColor(QColor(_tk()['text']))
        self.setZValue(2)
        self.setAcceptHoverEvents(True)
        self.document().setDocumentMargin(3)

    def paint(self, painter, option, widget=None):
        painter.setRenderHint(QPainter.Antialiasing)
        t = _tk()
        painter.setPen(QPen(self.arrow._color(), 1.2))
        painter.setBrush(QColor(t['surface']))
        painter.drawRoundedRect(self.boundingRect().adjusted(1, 1, -1, -1),
                                6, 6)
        super().paint(painter, option, widget)

    def hoverEnterEvent(self, event):
        self.arrow._set_hover(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self.arrow._set_hover(False)
        super().hoverLeaveEvent(event)


class RateArrow(QGraphicsPathItem):
    def __init__(self, src: CompartmentNode, dst: CompartmentNode,
                 is_pump: bool = False):
        super().__init__()
        self.src = src
        self.dst = dst
        self.is_pump = is_pump
        self._hover = False
        self.tip: QPointF | None = None        # arrowhead tip, scene coords
        self.direction = (0.0, 0.0)            # unit vector src -> dst
        src._arrows.append(self)
        dst._arrows.append(self)
        self.setZValue(-1)
        self.setAcceptHoverEvents(True)
        self._klabel: _RateLabel | None = None
        if not is_pump:
            self._klabel = _RateLabel(self)
        self._restyle()
        self.update_pos()

    def _color(self) -> QColor:
        t = _tk()
        if self._hover and self._delete_mode():
            return QColor(t['danger'])
        return QColor(t['accent'] if self.is_pump else t['success'])

    def _delete_mode(self) -> bool:
        sc = self.scene()
        return sc is not None and getattr(sc, '_mode', '') == 'delete'

    def _restyle(self):
        color = self._color()
        w = _PUMP_W if self.is_pump else _ARROW_W
        if self._hover:
            w += 1.2
        # Round caps/joins so the shaft meets the head without a notch.
        self.setPen(QPen(color, w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        self.setBrush(QBrush(color))
        if self._klabel is not None:
            self._klabel.setDefaultTextColor(
                QColor(_tk()['danger']) if color == QColor(_tk()['danger'])
                else QColor(_tk()['text']))
            self._klabel.update()

    def _set_hover(self, on: bool):
        self._hover = on
        self._restyle()

    def hoverEnterEvent(self, event):
        self._set_hover(True)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event):
        self._set_hover(False)
        super().hoverLeaveEvent(event)

    def shape(self) -> QPainterPath:
        """A fat hit area (a 2.8 px line is hard to hover or click)."""
        stroker = QPainterPathStroker()
        stroker.setWidth(14)
        out = stroker.createStroke(self.path())
        out.addPath(self.path())
        return out

    def set_label(self, text: str):
        if self._klabel:
            self._klabel.setPlainText(text)
            if self._klabel.scene() is None and self.scene():
                self.scene().addItem(self._klabel)
            self._repos_label()

    def _offset(self) -> float:
        """Sideways shift when the reverse arrow (dst -> src) also exists, so
        the two run side by side instead of on top of each other."""
        if self.is_pump:
            return 0.0
        for a in self.dst._arrows:
            if (a is not self and not a.is_pump
                    and a.src is self.dst and a.dst is self.src):
                return _PARALLEL_OFF
        return 0.0

    def _repos_label(self):
        """Caption beside the midpoint of the visible shaft: pushed off the
        line along its normal (to the upper side) by half the label's extent
        along that normal plus a margin, so it never sits on the line."""
        if self._klabel is None or self.tip is None:
            return
        ux, uy = self.direction
        nx, ny = -uy, ux
        # A back-and-forth pair is drawn offset to each arrow's own left, so
        # each caption goes on that same outer side (otherwise both land on
        # the upper side, on top of each other); a lone arrow prefers up.
        if self._offset() == 0.0 and (ny > 0 or (abs(ny) < 1e-9 and nx < 0)):
            nx, ny = -nx, -ny
        br = self._klabel.boundingRect()
        s = self.path().elementAt(0)
        mid = QPointF((s.x + self.tip.x()) / 2, (s.y + self.tip.y()) / 2)
        d = 8 + abs(nx) * br.width() / 2 + abs(ny) * br.height() / 2
        c = QPointF(mid.x() + nx * d, mid.y() + ny * d)
        self._klabel.setPos(c.x() - br.width() / 2, c.y() - br.height() / 2)

    def update_pos(self):
        self.prepareGeometryChange()
        g = _arrow_geometry(
            self.src.center(),
            (self.src.rect().width(), self.src.rect().height()),
            self.dst.center(),
            (self.dst.rect().width(), self.dst.rect().height()),
            self._offset())
        if g is None:
            self.setPath(QPainterPath())
            self.tip = None
        else:
            self.setPath(g[0])
            self.tip, self.direction = g[1], g[2]
        if self._klabel is not None:
            self._klabel.setVisible(self.tip is not None)
        self._repos_label()

    def remove_from_scene(self):
        for node in (self.src, self.dst):
            if self in node._arrows:
                node._arrows.remove(self)
        # A reverse partner that was drawn offset moves back to the centre line.
        for a in list(self.dst._arrows):
            if a.src is self.dst and a.dst is self.src and not a.is_pump:
                a.update_pos()
        if self._klabel and self._klabel.scene():
            self._klabel.scene().removeItem(self._klabel)
        if self.scene():
            self.scene().removeItem(self)




# ── Built-in templates ────────────────────────────────────────────────

def _template_sequential(n: int) -> list:
    """1>2>...>n>G as editor pairs."""
    return [(i, i + 1) for i in range(n - 1)] + [(n - 1, -1)]


def _template_branched(n: int) -> list:
    """Compartment 1 feeds 2 AND 3; 2 decays to ground; 3 carries on as a
    chain through any further compartments before decaying. Fewer than three
    compartments cannot branch, so those fall back to the sequential chain."""
    if n < 3:
        return _template_sequential(n)
    conns = [(0, 1), (0, 2), (1, -1)]
    conns += [(i, i + 1) for i in range(2, n - 1)]
    conns.append((n - 1, -1))
    return conns


def _template_parallel(n: int) -> list:
    """Every compartment decays to ground independently of the others."""
    return [(i, -1) for i in range(n)]


# name -> builder of the editor-convention connection list for n compartments
BUILTIN_TEMPLATES = {
    'Sequential chain': _template_sequential,
    'Branched (1 to 2 and 3)': _template_branched,
    'Parallel (independent decays)': _template_parallel,
}


# ── Scene ─────────────────────────────────────────────────────────────

class ModelScene(QGraphicsScene):
    # One-line guidance for the dialog's hint label while a rate is mid-draw.
    hint_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSceneRect(0, 0, 600, 550)
        self._mode = 'select'   # 'select' | 'add_rate' | 'delete'
        self._arrow_src: CompartmentNode | None = None
        self._tmp_line = None
        self._nodes: list[CompartmentNode] = []
        self._arrows: list[RateArrow] = []
        # Compartments the scene was seeded with (see mark_initial); empty for
        # a blank editor, in which case there is nothing to map.
        self._initial_ids: list[int] = []

        # Ground state is always present
        self._ground = self._add_node(
            -1, 'Ground state', 230, 490, is_ground=True
        )

        # Start with 2 compartments
        self.add_compartment(170, 60)
        self.add_compartment(370, 200)

    # ------------------------------------------------------------------
    def set_mode(self, mode: str):
        self._mode = mode
        if mode != 'add_rate':
            self._cancel_arrow()
        view = self.views()[0] if self.views() else None
        if view:
            cur = Qt.CrossCursor if mode == 'add_rate' else Qt.ArrowCursor
            view.setCursor(cur)
        for a in self._arrows:
            a._restyle()        # hover colour depends on the mode

    # ------------------------------------------------------------------
    def _add_node(self, node_id, name, x, y, is_ground=False):
        node = CompartmentNode(node_id, name, x, y, is_ground)
        self.addItem(node)
        if not is_ground:
            self._nodes.append(node)
        return node

    def _lowest_free_id(self) -> int:
        """Smallest compartment id not in use.

        A monotonic counter used to hand out ids, so deleting box 3 and
        adding a new one gave it id 4: the new box was numbered differently
        from the one it replaced, and the scheme had ids {0,1,2,4} for n = 4,
        which TargetModel.setup(n, ...) cannot represent.
        """
        used = {nd.node_id for nd in self._nodes}
        nid = 0
        while nid in used:
            nid += 1
        return nid

    def add_compartment(self, x=None, y=None):
        nid = self._lowest_free_id()
        cx = x if x is not None else 100 + (nid % 4) * 110
        cy = y if y is not None else 80  + (nid // 4) * 120
        # Default label is 1-based ('1', '2', …) to match the S1/S2/τ_12
        # convention every downstream view uses (component_labels(), the
        # Lifetimes tab, the SAS legend) — node_id itself stays 0-based,
        # it is only ever used for indexing/params, never shown.
        node = self._add_node(nid, str(nid + 1), cx, cy)
        # The first compartment is pumped by default - but only while nothing
        # else is: id 0 can be handed out again after it was deleted, and a
        # second pumped box must not appear behind the user's back.
        if nid == 0 and not any(
                nd.pumped for nd in self._nodes if nd is not node):
            node.set_pumped(True)
            self.add_pump_arrow(node)
        return node

    def add_pump_arrow(self, node: CompartmentNode):
        """Blue excitation arrow from ground → node."""
        # Remove old pump arrows to this node
        for a in list(self._arrows):
            if a.is_pump and a.dst == node:
                a.remove_from_scene()
                self._arrows.remove(a)
        arr = RateArrow(self._ground, node, is_pump=True)
        self.addItem(arr)
        self._arrows.append(arr)

    def remove_pump_arrow(self, node: CompartmentNode):
        """Drop the excitation arrow ground → node, if there is one."""
        for a in list(self._arrows):
            if a.is_pump and a.dst == node:
                a.remove_from_scene()
                self._arrows.remove(a)

    def set_node_pumped(self, node: CompartmentNode, pumped: bool):
        """Pump or unpump *node*, keeping the excitation arrow in step with
        the flag: get_model() reads the flag, the user reads the arrow, so
        the two must never disagree."""
        if node.is_ground:
            return
        node.set_pumped(pumped)
        if pumped:
            self.add_pump_arrow(node)
        else:
            self.remove_pump_arrow(node)

    def add_rate_arrow(self, src: CompartmentNode, dst: CompartmentNode):
        # Don't duplicate
        for a in self._arrows:
            if not a.is_pump and a.src == src and a.dst == dst:
                return
        arr = RateArrow(src, dst, is_pump=False)
        arr.set_label(self._arrow_text(src, dst))
        self.addItem(arr)
        if arr._klabel:
            self.addItem(arr._klabel)
        self._arrows.append(arr)
        # The reverse arrow (dst -> src), if any, now has to step aside.
        for a in self._arrows:
            if (a is not arr and not a.is_pump
                    and a.src is dst and a.dst is src):
                a.update_pos()

    @staticmethod
    def _arrow_text(src: CompartmentNode, dst: CompartmentNode) -> str:
        # 1-based, matching TargetModel._tau_key's own label convention
        # (log_tau_12 -> 'τ_12') so an arrow drawn here reads the same
        # number the fitted result's rate constant will carry.
        dst_name = dst.node_id + 1 if dst.node_id >= 0 else "G"
        return f'k{src.node_id + 1}→{dst_name}'

    def delete_item_at(self, pos: QPointF):
        item = self.itemAt(pos, QTransform())
        if item is None:
            return
        # Find parent node/arrow
        if isinstance(item, _RateLabel):
            item = item.arrow           # the caption stands for its arrow
        elif isinstance(item, QGraphicsTextItem):
            item = item.parentItem() or item
        if isinstance(item, CompartmentNode):
            if item.is_ground:
                return
            # Remove all connected arrows
            for a in list(self._arrows):
                if a.src == item or a.dst == item:
                    a.remove_from_scene()
                    self._arrows.remove(a)
            self._nodes.remove(item)
            self.removeItem(item)
        elif isinstance(item, RateArrow):
            item.remove_from_scene()
            self._arrows.remove(item)

    # ------------------------------------------------------------------
    # Mouse events
    # ------------------------------------------------------------------

    def _node_at(self, pos: QPointF) -> CompartmentNode | None:
        for item in self.items(pos):
            if isinstance(item, CompartmentNode):
                return item
        return None

    def mousePressEvent(self, event):
        if self._mode == 'select':
            super().mousePressEvent(event)
            return

        pos = event.scenePos()
        if self._mode == 'delete':
            self.delete_item_at(pos)
            return

        if self._mode == 'add_rate':
            node = self._node_at(pos)
            if node is None:
                self._cancel_arrow()
                return
            if self._arrow_src is None:
                self._arrow_src = node
                node.set_armed(True)
                self._tmp_line = self.addLine(
                    node.center().x(), node.center().y(),
                    pos.x(), pos.y(),
                    QPen(QColor(_tk()['accent']), 2.2, Qt.DashLine)
                )
                self._tmp_line.setZValue(10)
                self.hint_changed.emit(
                    'Add rate: now click the TARGET box '
                    '(Esc or click empty space to cancel)')
            else:
                # Complete arrow
                if node != self._arrow_src:
                    self.add_rate_arrow(self._arrow_src, node)
                self._cancel_arrow()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self._arrow_src is not None:
            self._cancel_arrow()
            event.accept()
            return
        super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mode == 'add_rate' and self._tmp_line and self._arrow_src:
            pos = event.scenePos()
            src = self._arrow_src.center()
            self._tmp_line.setLine(src.x(), src.y(), pos.x(), pos.y())
        super().mouseMoveEvent(event)

    def _cancel_arrow(self):
        if self._tmp_line:
            self.removeItem(self._tmp_line)
            self._tmp_line = None
        if self._arrow_src is not None:
            self._arrow_src.set_armed(False)
            if self._mode == 'add_rate':
                self.hint_changed.emit(
                    'Add rate: click the source box, then the target box')
        self._arrow_src = None

    # ------------------------------------------------------------------
    # Export model definition
    # ------------------------------------------------------------------

    def get_model_definition(self):
        """
        Returns
        -------
        n            : int  — number of compartments
        connections  : list[(from_id, to_id)]
                       to_id == -1 means → ground state
        pumped_ids   : list[int]

        Editor convention (see editor_to_model_pairs for TargetModel's).
        Ids are compacted to 0..n-1 first (see :meth:`compact_ids`), so the
        scheme returned is always one TargetModel.setup(n, ...) can build and
        is exactly the scheme drawn.
        """
        self.compact_ids()
        n = len(self._nodes)
        connections = []
        for a in self._arrows:
            if a.is_pump:
                continue
            fid = a.src.node_id
            tid = a.dst.node_id  # -1 if ground
            connections.append((fid, tid))
        pumped = [nd.node_id for nd in self._nodes if nd.pumped]
        return n, connections, pumped

    # ------------------------------------------------------------------
    # Id bookkeeping (compaction, and following compartments across an edit)
    # ------------------------------------------------------------------

    def compact_ids(self) -> dict:
        """Renumber the compartments to 0..n-1 in ascending id order, closing
        any gap left by a deletion. Returns {old id: new id}.

        Default numeric labels follow the new number (a box still called '4'
        becomes '3' when it becomes compartment 3); a label the user typed is
        kept. Rate-arrow captions and colours follow.
        A no-op when there is no gap.
        """
        order = sorted(self._nodes, key=lambda nd: nd.node_id)
        mapping = {nd.node_id: i for i, nd in enumerate(order)}
        if all(old == new for old, new in mapping.items()):
            return mapping
        for nd in order:
            old, new = nd.node_id, mapping[nd.node_id]
            was_default = nd.name() == str(old + 1)
            nd.set_node_id(new)
            if was_default:
                nd.set_name(str(new + 1))
            else:
                nd._refresh_label()
        for a in self._arrows:
            if not a.is_pump:
                a.set_label(self._arrow_text(a.src, a.dst))
        return mapping

    def mark_initial(self):
        """Record the compartments currently drawn as the scheme the editor
        was opened with. :meth:`id_map` reports what became of each."""
        self._initial_ids = [nd.node_id for nd in self._nodes]
        for nd in self._nodes:
            nd.origin = nd.node_id

    def id_map(self) -> dict:
        """{id in the initial scheme: its id now, or None if it was deleted}.

        Followed through the box itself (``origin``), not through the number:
        after deleting box 3 and drawing a new one that reuses id 3, the old
        3 is None - the new box is a different compartment. Compacts first,
        so the answer is in the numbering get_model_definition() returns.
        Empty when the editor was opened blank (nothing to follow).
        """
        self.compact_ids()
        now = {nd.origin: nd.node_id for nd in self._nodes
               if nd.origin is not None}
        return {o: now.get(o) for o in self._initial_ids}

    # ------------------------------------------------------------------
    # Scheme I/O
    # ------------------------------------------------------------------

    def clear_model(self):
        """Remove every non-ground compartment and every arrow."""
        for a in list(self._arrows):
            a.remove_from_scene()
        self._arrows.clear()
        for nd in list(self._nodes):
            self.removeItem(nd)
        self._nodes.clear()
        # Nothing drawn before this call can be followed any more.
        self._initial_ids = []
        self._cancel_arrow()

    def load_scheme(self, n: int, connections, pumped):
        """Replace the current scene with the scheme (n, connections,
        pumped), all in the EDITOR convention. Nodes and arrows are built
        directly; compartments are laid out on the default grid."""
        self.clear_model()
        for i in range(int(n)):
            x = 100 + (i % 4) * 110
            y = 80 + (i // 4) * 120
            self._add_node(i, str(i + 1), x, y)
        nodes_by_id = {nd.node_id: nd for nd in self._nodes}
        for (fid, tid) in connections:
            src = nodes_by_id.get(fid)
            dst = nodes_by_id.get(tid) if tid != -1 else self._ground
            if src is None or dst is None:
                continue
            self.add_rate_arrow(src, dst)
        for pid in pumped:
            node = nodes_by_id.get(pid)
            if node is not None:
                self.set_node_pumped(node, True)


# ── Editor dialog ─────────────────────────────────────────────────────

class ModelEditorDialog(QDialog):
    def __init__(self, parent=None, initial=None):
        """*initial* is an optional (n, connections, pumped) scheme in the
        editor convention; None starts from the blank two-box canvas."""
        super().__init__(parent)
        self.setWindowTitle('Target Model Editor')
        resize_to_screen(self, 680, 620)
        # {id in the scheme this editor was OPENED with: its id in the scheme
        # it returns, or None if the box was deleted}. Filled in by
        # get_model(); empty when opened blank, or after a template replaced
        # the scheme - the caller then treats every id as unchanged.
        self.id_map: dict = {}
        self._build()
        # Seed the canvas with an existing scheme so reopening the editor
        # shows the model currently in use - compartments, rate arrows and
        # pumped states - instead of a blank canvas. The user can add or
        # remove parts without redrawing from scratch.
        if initial is not None:
            try:
                self.scene.load_scheme(*initial)
                self.scene.mark_initial()
            except Exception:
                logging.getLogger(__name__).debug(
                    'ModelEditorDialog: could not seed initial scheme',
                    exc_info=True)

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)

        # ── Template row ─────────────────────────────────────────────
        # Built-in starting points only; nothing is saved between sessions.
        tmpl_row = QHBoxLayout()
        tmpl_row.setContentsMargins(2, 0, 2, 0)
        tmpl_row.addWidget(QLabel('Template:'))
        self.cmb_template = QComboBox()
        self.cmb_template.setMinimumWidth(220)
        self.cmb_template.addItems(list(BUILTIN_TEMPLATES))
        self.cmb_template.setToolTip(
            'A starting scheme for the current number of compartments')
        tmpl_row.addWidget(self.cmb_template, stretch=1)
        self.btn_template_apply = QPushButton('Apply')
        self.btn_template_apply.setToolTip(
            'Replace the current scheme with the selected template')
        _i = _icon('fa5s.check')
        if _i is not None:
            self.btn_template_apply.setIcon(_i)
        tmpl_row.addWidget(self.btn_template_apply)
        root.addLayout(tmpl_row)
        self.btn_template_apply.clicked.connect(self._on_template_apply)

        # ── Toolbar ──────────────────────────────────────────────────
        # Icon + text beside each other (text only when qtawesome is not
        # installed); the three mode buttons are checkable and mutually
        # exclusive (QActionGroup) so the active mode is always visible,
        # the rest are one-shot actions.
        tb = QToolBar()
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        tb.setMovable(False)
        tb.setIconSize(QSize(18, 18))
        self._mode_group = QActionGroup(self)
        self._mode_group.setExclusive(True)

        def _btn(label, icon, slot, tip, mode=False):
            act = QAction(label, self)
            ic = _icon(icon)
            if ic is not None:
                act.setIcon(ic)
            act.setToolTip(tip)
            act.setStatusTip(tip)
            if mode:
                act.setCheckable(True)
                self._mode_group.addAction(act)
            act.triggered.connect(lambda *_a, s=slot: s())
            tb.addAction(act)
            return act

        self._act_select = _btn(
            'Select', 'fa5s.mouse-pointer', self._mode_select,
            'Select mode: drag compartments to move them, click to select',
            mode=True)
        self._act_select.setChecked(True)
        self._act_add = _btn(
            'Add compartment', 'fa5s.plus-square', self._add_state,
            'Add a new compartment (the lowest free number)')
        self._act_rate = _btn(
            'Add rate', 'fa5s.long-arrow-alt-right', self._mode_rate,
            'Add-rate mode: click the source box, then the target box',
            mode=True)
        self._act_delete = _btn(
            'Delete', 'fa5s.trash-alt', self._mode_delete,
            'Delete mode: click a compartment or a rate arrow to remove it',
            mode=True)
        self._act_clear = _btn(
            'Clear', 'fa5s.eraser', self._clear_all,
            'Remove every compartment and rate arrow')
        tb.addSeparator()
        self._act_pump = _btn(
            'Toggle pump', 'fa5s.bolt', self._toggle_pump,
            'Toggle "initially pumped" on the selected compartment '
            '(blue border + excitation arrow)')
        root.addWidget(tb)

        # ── Hint labels ──────────────────────────────────────────────
        # One line that follows the active mode, and a static legend.
        self._hint = QLabel(self._MODE_HINTS['select'])
        self._hint.setStyleSheet(
            f"color: {_tk()['text']}; font-weight: 600; padding: 2px 4px;")
        root.addWidget(self._hint)
        self._legend = QLabel(
            'Blue border = initially pumped  |  Right-click a box: '
            'rename / pump')
        self._legend.setStyleSheet(
            f"color: {_tk()['mute']}; font-size: 11px; padding: 0 4px;")
        root.addWidget(self._legend)

        # ── Scene + View ─────────────────────────────────────────────
        self.scene = ModelScene()
        self.scene.hint_changed.connect(self._hint.setText)
        self.scene.setBackgroundBrush(QBrush(QColor(_tk()['surface'])))
        self.view  = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.Antialiasing)
        self.view.setDragMode(QGraphicsView.RubberBandDrag)
        self.view.setFrameShape(QGraphicsView.StyledPanel)
        root.addWidget(self.view, stretch=1)

        # ── Buttons ──────────────────────────────────────────────────
        btns = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        root.addWidget(btns)

    # ------------------------------------------------------------------
    _MODE_HINTS = {
        'select': 'Select: drag a box to move it, click to select '
                  '(then Toggle pump acts on it)',
        'add_rate': 'Add rate: click the source box, then the target box',
        'delete': 'Delete: click a compartment or a rate arrow to remove it',
    }

    def _set_mode_ui(self, mode: str):
        """Scene mode + the matching checked button and hint line. The group
        is exclusive, so checking one unchecks the others."""
        self.scene.set_mode(mode)
        self.view.setDragMode(QGraphicsView.RubberBandDrag if mode == 'select'
                              else QGraphicsView.NoDrag)
        {'select': self._act_select, 'add_rate': self._act_rate,
         'delete': self._act_delete}[mode].setChecked(True)
        self._hint.setText(self._MODE_HINTS[mode])

    def _mode_select(self, checked=True):
        self._set_mode_ui('select')

    def _mode_rate(self, checked=True):
        self._set_mode_ui('add_rate')

    def _mode_delete(self, *_):
        self._set_mode_ui('delete')

    def _clear_all(self, *_):
        if self.scene._nodes:
            reply = QMessageBox.question(
                self, 'Clear scheme',
                'Remove every compartment and rate arrow?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
        self.scene.clear_model()
        self._mode_select()

    def _add_state(self, *_):
        # Add near centre of view
        ctr = self.view.mapToScene(self.view.viewport().rect().center())
        import random
        self.scene.add_compartment(
            ctr.x() + random.randint(-80, 80),
            ctr.y() + random.randint(-80, 80)
        )
        self._mode_select()

    def _toggle_pump(self, *_):
        for item in self.scene.selectedItems():
            if isinstance(item, CompartmentNode) and not item.is_ground:
                self.scene.set_node_pumped(item, not item.pumped)

    # ------------------------------------------------------------------
    # Template handler
    # ------------------------------------------------------------------

    def _on_template_apply(self, *_):
        """Replace the scheme with the selected built-in template, built for
        the number of compartments currently drawn (at least one)."""
        build = BUILTIN_TEMPLATES.get(self.cmb_template.currentText())
        if build is None:
            return
        n = max(1, len(self.scene._nodes))
        self.scene.load_scheme(n, build(n), [0])
        self._mode_select()

    # ------------------------------------------------------------------
    def get_model(self):
        """Return (n, connections, pumped_ids) after dialog accepted, in the
        editor convention (0-based ids, to_id == -1 for the ground state).
        Also records :attr:`id_map` for the caller."""
        definition = self.scene.get_model_definition()
        self.id_map = self.scene.id_map()
        return definition
