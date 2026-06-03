import sys
import cv2
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QPushButton, 
                             QLabel, QFileDialog, QVBoxLayout, QHBoxLayout, 
                             QComboBox, QSlider, QGroupBox, QGraphicsView, 
                             QGraphicsScene, QGraphicsPixmapItem, QCheckBox, QSplitter, QDialog)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap, QPainter, QAction, QKeySequence

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from image_processor import ImageProcessor

DARK_STYLE = """
    QMainWindow, QDialog { background-color: #1e1e1e; }
    QGroupBox { color: #e0e0e0; font-weight: bold; border: 1px solid #3a3a3a; margin-top: 10px; padding-top: 10px; background-color: #252526; }
    QPushButton { background-color: #333333; color: #ffffff; border: 1px solid #555555; padding: 6px; border-radius: 4px; }
    QPushButton:hover { background-color: #444444; border: 1px solid #007acc; }
    QPushButton:disabled { background-color: #222222; color: #555555; border: 1px solid #333333; }
    QLabel { color: #d4d4d4; }
    QSlider::groove:horizontal { height: 4px; background: #444444; }
    QSlider::handle:horizontal { background: #007acc; width: 12px; margin: -4px 0; border-radius: 6px; }
    QComboBox { background-color: #333333; color: white; border: 1px solid #555555; padding: 3px; }
    QCheckBox { color: #d4d4d4; }
"""

class BitwiseDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Operasi Logika Gambar")
        self.setStyleSheet(DARK_STYLE)
        self.resize(350, 180)
        
        self.img2_path = None
        self.cv_img2 = None
        self.selected_op = None

        layout = QVBoxLayout(self)
        
        self.btn_browse = QPushButton("📁 Pilih Gambar Kedua")
        self.btn_browse.clicked.connect(self.browse_image2)
        self.lbl_status = QLabel("Gambar belum dipilih")
        self.lbl_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.combo_op = QComboBox()
        self.combo_op.addItems(["Pilih Jenis Operasi Logika", "Bitwise AND", "Bitwise OR", "Bitwise XOR"])
        
        btn_action_layout = QHBoxLayout()
        self.btn_ok = QPushButton("Terapkan Efek")
        self.btn_ok.clicked.connect(self.accept_values)
        self.btn_cancel = QPushButton("Batal")
        self.btn_cancel.clicked.connect(self.reject)
        btn_action_layout.addWidget(self.btn_ok)
        btn_action_layout.addWidget(self.btn_cancel)
        
        layout.addWidget(self.btn_browse)
        layout.addWidget(self.lbl_status)
        layout.addWidget(self.combo_op)
        layout.addLayout(btn_action_layout)

    def browse_image2(self):
        path, _ = QFileDialog.getOpenFileName(self, "Buka Gambar Kedua", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self.img2_path = path
            self.cv_img2 = cv2.imread(path)
            filename = path.split("/")[-1]
            self.lbl_status.setText(f"✓ Dimuat: {filename}")

    def accept_values(self):
        if self.cv_img2 is None:
            self.lbl_status.setText("⚠️ Error: Harus pilih gambar dulu!")
            return
        if "Pilih" in self.combo_op.currentText():
            self.lbl_status.setText("⚠️ Error: Pilih jenis operasi logika!")
            return
        self.selected_op = self.combo_op.currentText()
        self.accept()


class HistogramWidget(FigureCanvas):
    def __init__(self, parent=None):
        fig = Figure(figsize=(3, 1.8), dpi=80, facecolor='#252526')
        self.ax = fig.add_subplot(111)
        self.ax.set_facecolor('#1e1e1e')
        fig.tight_layout()
        super().__init__(fig)
        self.ax.set_xlim([0, 256])
        self.current_img = None
        self.show_red = self.show_green = self.show_blue = self.show_gray = True

    def set_filter(self, r, g, b, gray):
        self.show_red, self.show_green, self.show_blue, self.show_gray = r, g, b, gray
        if self.current_img is not None: self.update_histogram(self.current_img)

    def update_histogram(self, cv_img):
        self.current_img = cv_img
        self.ax.clear()
        self.ax.set_xlim([0, 256])
        self.ax.get_yaxis().set_visible(False)
        self.ax.tick_params(colors='#d4d4d4')
        
        hist_data = ImageProcessor.get_histogram_data(cv_img)
        if hist_data is None:
            self.draw()
            return

        if 'gray' in hist_data:
            if self.show_gray:
                self.ax.plot(hist_data['gray'], color='#ffffff', label='Gray')
                self.ax.fill_between(range(256), hist_data['gray'].flatten(), color='gray', alpha=0.3)
        else:
            if self.show_red: self.ax.plot(hist_data['red'], color='#ff4444', alpha=0.8)
            if self.show_green: self.ax.plot(hist_data['green'], color='#44cc44', alpha=0.8)
            if self.show_blue: self.ax.plot(hist_data['blue'], color='#4444ff', alpha=0.8)
        self.draw()


class ImageCanvas(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)

    def set_image(self, cv_img):
        if cv_img is None: return
        if len(cv_img.shape) == 2:
            h, w = cv_img.shape
            q_img = QImage(cv_img.data, w, h, w, QImage.Format.Format_Grayscale8)
        else:
            h, w, ch = cv_img.shape
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            q_img = QImage(rgb_img.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        self.pixmap_item.setPixmap(pixmap)
        self.scene.setSceneRect(0, 0, w, h)

    def wheelEvent(self, event):
        zoom_factor = 1.25
        if event.angleDelta().y() > 0: self.scale(zoom_factor, zoom_factor)
        else: self.scale(1 / zoom_factor, 1 / zoom_factor)

    def fit_in_view_custom(self):
        self.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


class ProfessionalPhotoEditor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Creative Studio Photo Editor - Aspect Ratio Guarded")
        self.setGeometry(100, 100, 1400, 900)
        self.setStyleSheet(DARK_STYLE)

        self.img_original = None
        self.img_current = None
        self.img_checkpoint = None 
        self.undo_stack = []
        self.redo_stack = []

        self.init_ui()
        self.setup_shortcuts()
        self.toggle_sliders_visibility()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        self.splitter = QSplitter(Qt.Orientation.Horizontal)

        # ================= 1. LEFT PANEL =================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        io_group = QGroupBox("Berkas & Navigasi")
        io_layout = QVBoxLayout(io_group)
        self.btn_open = QPushButton("📂 Buka Foto")
        self.btn_open.clicked.connect(self.open_file)
        self.btn_save = QPushButton("💾 Simpan Hasil")
        self.btn_save.clicked.connect(self.save_file)
        hist_btn_layout = QHBoxLayout()
        self.btn_undo = QPushButton("⟲ Undo")
        self.btn_undo.clicked.connect(self.apply_undo)
        self.btn_redo = QPushButton("⟳ Redo")
        self.btn_redo.clicked.connect(self.apply_redo)
        hist_btn_layout.addWidget(self.btn_undo)
        hist_btn_layout.addWidget(self.btn_redo)
        io_layout.addWidget(self.btn_open)
        io_layout.addWidget(self.btn_save)
        io_layout.addLayout(hist_btn_layout)
        left_layout.addWidget(io_group)

        color_group = QGroupBox("Filter Warna & Geometri")
        color_layout = QVBoxLayout(color_group)
        self.btn_gray = QPushButton("Grayscale")
        self.btn_gray.clicked.connect(self.apply_grayscale_checked)
        self.btn_negative = QPushButton("Invert (Negatif)")
        self.btn_negative.clicked.connect(lambda: self.execute_effect(ImageProcessor.to_negative))
        self.btn_equalize = QPushButton("Ekualisasi Histogram")
        self.btn_equalize.clicked.connect(lambda: self.execute_effect(ImageProcessor.equalize_histogram))
        
        self.btn_bitwise = QPushButton("💻 Operasi Logika Bitwise")
        self.btn_bitwise.clicked.connect(self.trigger_bitwise_dialog)
        
        self.combo_channel = QComboBox()
        self.combo_channel.addItems(["Ekstrak/Gabung Channel Warna", "Red", "Green", "Blue", "Gabungkan Kembali (RGB)"])
        self.combo_channel.currentIndexChanged.connect(self.run_channel_operations)
        
        self.combo_geom = QComboBox()
        self.combo_geom.addItems(["Transformasi Geometri", "Resize Image"])
        self.combo_geom.currentIndexChanged.connect(self.toggle_sliders_visibility)

        color_layout.addWidget(self.btn_gray)
        color_layout.addWidget(self.btn_negative)
        color_layout.addWidget(self.btn_equalize)
        color_layout.addWidget(self.btn_bitwise)
        color_layout.addWidget(self.combo_channel)
        color_layout.addWidget(self.combo_geom)
        left_layout.addWidget(color_group)

        conv_group = QGroupBox("Filter Spasial & Bentuk")
        conv_layout = QVBoxLayout(conv_group)
        self.combo_conv = QComboBox()
        self.combo_conv.addItems(["Pilih Kernel Konvolusi", "Gaussian Blur", "Averaging Blur", "Sharpening"])
        self.combo_conv.currentIndexChanged.connect(self.on_filter_dropdown_changed)
        
        self.combo_morph = QComboBox()
        self.combo_morph.addItems(["Pilih Metode Morfologi", "Dilation (Dilatasi)", "Erosion (Erosi)", "Opening", "Closing"])
        self.combo_morph.currentIndexChanged.connect(self.on_filter_dropdown_changed)
        
        conv_layout.addWidget(self.combo_conv)
        conv_layout.addWidget(self.combo_morph)
        left_layout.addWidget(conv_group)

        # ================= 2. CENTER CANVAS =================
        self.canvas = ImageCanvas()

        # ================= 3. RIGHT PANEL =================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.adjust_group = QGroupBox("Penyesuaian Parameter")
        adjust_layout = QVBoxLayout(self.adjust_group)
        
        self.container_bright = QWidget()
        cb_lay = QVBoxLayout(self.container_bright)
        cb_lay.addWidget(QLabel("Kecerahan (Brightness):"))
        self.slide_bright = QSlider(Qt.Orientation.Horizontal)
        self.slide_bright.setRange(-100, 100)
        self.slide_bright.setValue(0)
        self.slide_bright.sliderReleased.connect(self.run_interactive_adjustments)
        cb_lay.addWidget(self.slide_bright)
        adjust_layout.addWidget(self.container_bright)

        self.container_contrast = QWidget()
        cc_lay = QVBoxLayout(self.container_contrast)
        cc_lay.addWidget(QLabel("Kontras (Contrast):"))
        self.slide_contrast = QSlider(Qt.Orientation.Horizontal)
        self.slide_contrast.setRange(10, 30)
        self.slide_contrast.setValue(10)
        self.slide_contrast.sliderReleased.connect(self.run_interactive_adjustments)
        cc_lay.addWidget(self.slide_contrast)
        adjust_layout.addWidget(self.container_contrast)

        self.container_thresh = QWidget()
        ct_lay = QVBoxLayout(self.container_thresh)
        ct_lay.addWidget(QLabel("Threshold (Biner):"))
        self.slide_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slide_thresh.setRange(0, 255)
        self.slide_thresh.setValue(127)
        self.slide_thresh.sliderReleased.connect(self.run_interactive_threshold)
        ct_lay.addWidget(self.slide_thresh)
        adjust_layout.addWidget(self.container_thresh)

        self.container_conv_slider = QWidget()
        conv_s_lay = QVBoxLayout(self.container_conv_slider)
        conv_s_lay.addWidget(QLabel("Ukuran Kernel Konvolusi:"))
        self.slide_conv_k = QSlider(Qt.Orientation.Horizontal)
        self.slide_conv_k.setRange(3, 15)
        self.slide_conv_k.setSingleStep(2)
        self.slide_conv_k.setValue(3)
        self.slide_conv_k.sliderReleased.connect(self.run_interactive_filter)
        conv_s_lay.addWidget(self.slide_conv_k)
        adjust_layout.addWidget(self.container_conv_slider)

        self.container_morph_slider = QWidget()
        morph_s_lay = QVBoxLayout(self.container_morph_slider)
        morph_s_lay.addWidget(QLabel("Ukuran Kernel Morfologi:"))
        self.slide_morph_k = QSlider(Qt.Orientation.Horizontal)
        self.slide_morph_k.setRange(3, 15)
        self.slide_morph_k.setSingleStep(2)
        self.slide_morph_k.setValue(3)
        self.slide_morph_k.sliderReleased.connect(self.run_interactive_filter)
        morph_s_lay.addWidget(self.slide_morph_k)
        adjust_layout.addWidget(self.container_morph_slider)

        self.container_resize_slider = QWidget()
        resize_s_lay = QVBoxLayout(self.container_resize_slider)
        resize_s_lay.addWidget(QLabel("Skala Ukuran Gambar (%):"))
        self.slide_resize = QSlider(Qt.Orientation.Horizontal)
        self.slide_resize.setRange(10, 200)
        self.slide_resize.setValue(100)
        self.slide_resize.sliderReleased.connect(self.run_interactive_resize)
        resize_s_lay.addWidget(self.slide_resize)
        adjust_layout.addWidget(self.container_resize_slider)

        right_layout.addWidget(self.adjust_group)

        hist_group = QGroupBox("Grafik Analisis Histogram")
        hist_layout = QVBoxLayout(hist_group)
        cb_layout = QHBoxLayout()
        self.cb_r, self.cb_g, self.cb_b, self.cb_gray = QCheckBox("R"), QCheckBox("G"), QCheckBox("B"), QCheckBox("Gray")
        for cb in [self.cb_r, self.cb_g, self.cb_b, self.cb_gray]:
            cb.setChecked(True)
            cb.stateChanged.connect(self.on_hist_filter_changed)
            cb_layout.addWidget(cb)
        hist_layout.addLayout(cb_layout)
        self.hist_plot = HistogramWidget()
        hist_layout.addWidget(self.hist_plot)
        right_layout.addWidget(hist_group)

        self.btn_fit = QPushButton("🔍 Reset Zoom")
        self.btn_fit.clicked.connect(self.canvas.fit_in_view_custom)
        self.btn_reset = QPushButton("❌ Reset Gambar Awal")
        self.btn_reset.setStyleSheet("background-color: #a83232; color: white;")
        self.btn_reset.clicked.connect(self.reset_editor)
        right_layout.addWidget(self.btn_fit)
        right_layout.addWidget(self.btn_reset)

        self.splitter.addWidget(left_panel)
        self.splitter.addWidget(self.canvas)
        self.splitter.addWidget(right_panel)
        
        self.splitter.setSizes([1, 10000, 1])
        left_panel.setMinimumWidth(260)
        right_panel.setMinimumWidth(260)

        main_layout.addWidget(self.splitter)
        self.update_history_ui()

    def setup_shortcuts(self):
        self.undo_action = QAction(self)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.undo_action.triggered.connect(self.apply_undo)
        self.addAction(self.undo_action)

        self.redo_action = QAction(self)
        self.redo_action.setShortcut(QKeySequence("Ctrl+Y"))
        self.redo_action.triggered.connect(self.apply_redo)
        self.addAction(self.redo_action)

    def toggle_sliders_visibility(self):
        self.container_bright.setVisible(False)
        self.container_contrast.setVisible(False)
        self.container_thresh.setVisible(False)
        self.container_conv_slider.setVisible(False)
        self.container_morph_slider.setVisible(False)
        self.container_resize_slider.setVisible(False)
        self.adjust_group.setVisible(False)

        show_group = False
        if "Pilih" not in self.combo_conv.currentText():
            self.container_conv_slider.setVisible(True)
            show_group = True
        elif "Pilih" not in self.combo_morph.currentText():
            self.container_morph_slider.setVisible(True)
            show_group = True
        elif self.combo_geom.currentText() == "Resize Image":
            self.container_resize_slider.setVisible(True)
            show_group = True

        if not show_group and self.img_current is not None:
            self.container_bright.setVisible(True)
            self.container_contrast.setVisible(True)
            if len(self.img_current.shape) == 2:
                self.container_thresh.setVisible(True)
            show_group = True
        self.adjust_group.setVisible(show_group)

    def on_filter_dropdown_changed(self):
        sender = self.sender()
        if sender == self.combo_conv and "Pilih" not in self.combo_conv.currentText():
            self.combo_morph.setCurrentIndex(0)
            self.combo_geom.setCurrentIndex(0)
        elif sender == self.combo_morph and "Pilih" not in self.combo_morph.currentText():
            self.combo_conv.setCurrentIndex(0)
            self.combo_geom.setCurrentIndex(0)
        self.toggle_sliders_visibility()
        self.run_interactive_filter()

    def on_hist_filter_changed(self):
        self.hist_plot.set_filter(self.cb_r.isChecked(), self.cb_g.isChecked(), self.cb_b.isChecked(), self.cb_gray.isChecked())

    def update_history_ui(self):
        self.btn_undo.setEnabled(len(self.undo_stack) > 0)
        self.btn_redo.setEnabled(len(self.redo_stack) > 0)

    def reset_slider_ui_values(self):
        for s in [self.slide_bright, self.slide_contrast, self.slide_thresh, self.slide_conv_k, self.slide_morph_k, self.slide_resize]:
            s.blockSignals(True)
        self.slide_bright.setValue(0)
        self.slide_contrast.setValue(10)
        self.slide_thresh.setValue(127)
        self.slide_conv_k.setValue(3)
        self.slide_morph_k.setValue(3)
        self.slide_resize.setValue(100)
        for s in [self.slide_bright, self.slide_contrast, self.slide_thresh, self.slide_conv_k, self.slide_morph_k, self.slide_resize]:
            s.blockSignals(False)

    def commit_current_to_checkpoint(self):
        if self.img_current is not None:
            self.img_checkpoint = self.img_current.copy()
            self.reset_slider_ui_values()
            self.toggle_sliders_visibility()

    def trigger_bitwise_dialog(self):
        if self.img_current is None: return
        dialog = BitwiseDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.execute_effect(lambda img: ImageProcessor.apply_bitwise_operation(img, dialog.cv_img2, dialog.selected_op))

    def run_interactive_adjustments(self):
        if self.img_checkpoint is not None:
            b = self.slide_bright.value()
            c = self.slide_contrast.value() / 10.0
            processed = ImageProcessor.adjust_properties(self.img_checkpoint, b, c)
            if not ImageProcessor.is_image_equal(processed, self.img_current):
                self.undo_stack.append(self.img_current.copy())
                self.redo_stack.clear()
                self.img_current = processed
                self.canvas.set_image(self.img_current)
                self.hist_plot.update_histogram(self.img_current)
                self.update_history_ui()

    def run_interactive_threshold(self):
        if self.img_checkpoint is not None:
            val = self.slide_thresh.value()
            processed = ImageProcessor.apply_threshold(self.img_checkpoint, val)
            if not ImageProcessor.is_image_equal(processed, self.img_current):
                self.undo_stack.append(self.img_current.copy())
                self.redo_stack.clear()
                self.img_current = processed
                self.canvas.set_image(self.img_current)
                self.hist_plot.update_histogram(self.img_current)
                self.update_history_ui()

    def run_interactive_filter(self):
        if self.img_checkpoint is not None:
            conv_type = self.combo_conv.currentText()
            morph_type = self.combo_morph.currentText()
            processed = None
            if "Pilih" not in conv_type:
                k_size = self.slide_conv_k.value()
                processed = ImageProcessor.apply_convolution(self.img_checkpoint, conv_type, k_size)
            elif "Pilih" not in morph_type:
                k_size = self.slide_morph_k.value()
                processed = ImageProcessor.apply_morphology(self.img_checkpoint, morph_type, k_size)
            if processed is not None and not ImageProcessor.is_image_equal(processed, self.img_current):
                self.undo_stack.append(self.img_current.copy())
                self.redo_stack.clear()
                self.img_current = processed
                self.canvas.set_image(self.img_current)
                self.hist_plot.update_histogram(self.img_current)
                self.update_history_ui()

    def run_interactive_resize(self):
        if self.img_checkpoint is not None:
            scale = self.slide_resize.value()
            processed = ImageProcessor.resize_image(self.img_checkpoint, scale)
            if not ImageProcessor.is_image_equal(processed, self.img_current):
                self.undo_stack.append(self.img_current.copy())
                self.redo_stack.clear()
                self.img_current = processed
                self.canvas.set_image(self.img_current)
                self.hist_plot.update_histogram(self.img_current)
                self.update_history_ui()

    def run_channel_operations(self):
        selected = self.combo_channel.currentText()
        if self.img_current is not None and "Extract" not in selected:
            if selected == "Gabungkan Kembali (RGB)":
                if self.img_original is not None:
                    self.undo_stack.append(self.img_current.copy())
                    self.redo_stack.clear()
                    self.img_current = self.img_original.copy()
                    self.canvas.set_image(self.img_current)
                    self.hist_plot.update_histogram(self.img_current)
                    self.commit_current_to_checkpoint()
                    self.update_history_ui()
            else:
                self.execute_effect(lambda img: ImageProcessor.split_channels(img, selected))
            self.combo_channel.setCurrentIndex(0)

    def execute_effect(self, processing_function):
        if self.img_current is not None:
            processed = processing_function(self.img_current)
            if ImageProcessor.is_image_equal(processed, self.img_current): return 
            self.undo_stack.append(self.img_current.copy())
            self.redo_stack.clear()
            self.img_current = processed
            self.canvas.set_image(self.img_current)
            self.hist_plot.update_histogram(self.img_current)
            self.commit_current_to_checkpoint()
            self.update_history_ui()

    def apply_undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.img_current.copy())
            self.img_current = self.undo_stack.pop()
            self.canvas.set_image(self.img_current)
            self.hist_plot.update_histogram(self.img_current)
            self.commit_current_to_checkpoint()
            self.update_history_ui()

    def apply_redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.img_current.copy())
            self.img_current = self.redo_stack.pop()
            self.canvas.set_image(self.img_current)
            self.hist_plot.update_histogram(self.img_current)
            self.commit_current_to_checkpoint()
            self.update_history_ui()

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Buka Gambar", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            self.img_original = cv2.imread(path)
            self.img_current = self.img_original.copy()
            self.undo_stack.clear()
            self.redo_stack.clear()
            self.canvas.set_image(self.img_current)
            self.canvas.fit_in_view_custom()
            self.hist_plot.update_histogram(self.img_current)
            self.commit_current_to_checkpoint()
            self.update_history_ui()

    def save_file(self):
        if self.img_current is not None:
            path, selected_filter = QFileDialog.getSaveFileName(self, "Simpan Gambar", "", "PNG (*.png);;JPEG (*.jpg)")
            if path:
                if not path.lower().endswith(('.png', '.jpg', '.jpeg')):
                    if "PNG" in selected_filter: path += ".png"
                    elif "JPEG" in selected_filter: path += ".jpg"
                cv2.imwrite(path, self.img_current)

    def apply_grayscale_checked(self):
        if self.img_current is not None:
            if len(self.img_current.shape) == 2: return 
            self.execute_effect(ImageProcessor.to_grayscale)

    def reset_editor(self):
        if self.img_original is not None:
            self.undo_stack.append(self.img_current.copy())
            self.redo_stack.clear()
            self.img_current = self.img_original.copy()
            self.combo_conv.setCurrentIndex(0)
            self.combo_morph.setCurrentIndex(0)
            self.combo_geom.setCurrentIndex(0)
            self.canvas.set_image(self.img_current)
            self.hist_plot.update_histogram(self.img_current)
            self.commit_current_to_checkpoint()
            self.update_history_ui()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    editor = ProfessionalPhotoEditor()
    editor.show()
    sys.exit(app.exec())