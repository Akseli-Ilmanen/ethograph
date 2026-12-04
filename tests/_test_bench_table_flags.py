"""Ad-hoc: what a per-cell setFlags costs on a visible, sorted, resize-to-contents table."""

import time

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication, QHeaderView, QTableWidget, QTableWidgetItem


def _table(sorting: bool, resize: bool) -> QTableWidget:
    table = QTableWidget(193, 10)
    for r in range(193):
        for c in range(10):
            item = QTableWidgetItem()
            item.setData(Qt.DisplayRole, r * c)
            table.setItem(r, c, item)
    table.setSortingEnabled(sorting)
    if resize:
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    table.show()
    QApplication.processEvents()
    return table


def _touch(table: QTableWidget) -> float:
    t0 = time.perf_counter()
    for r in range(193):
        for c in range(10):
            item = table.item(r, c)
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    QApplication.processEvents()
    return (time.perf_counter() - t0) * 1000


def test_bench(qapp):
    for sorting in (False, True):
        for resize in (False, True):
            table = _table(sorting, resize)
            plain = _touch(table)
            table.model().blockSignals(True)
            blocked = _touch(table)
            table.model().blockSignals(False)
            print(f"\nsorting={sorting} resize={resize}: {plain:.0f} ms, model signals blocked: {blocked:.0f} ms")
            table.close()
