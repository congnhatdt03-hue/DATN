# -*- coding: utf-8 -*-

from __future__ import print_function

import json
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from stator_core import CONFIG, process_single_image


class StatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ thống nhận diện tâm và góc xoay stator motor")
        self.root.geometry("1360x820")
        self.root.configure(bg="#1e1e2e")

        self.font_family = "Segoe UI"
        self.font_header = (self.font_family, 16, "bold")
        self.font_body = (self.font_family, 10)
        self.font_small = (self.font_family, 9)

        self.current_results = []
        self.image_list = []
        self.current_image_idx = 0

        self.input_mode = "single"
        self.single_image_path = None
        self.folder_path = None
        self.folder_images = []
        self.current_folder_index = 0
        self.is_running = False
        self.stop_requested = False

        self.display_photo = None
        self.logo_photo = None
        self.template_path = ""
        self.last_annotated = None

        self._build_ui()

    def _build_ui(self):
        header = tk.Frame(self.root, bg="#313244", height=60)
        header.pack(fill="x", pady=(0, 2))

        logo_path = r"C:\Users\congn\Desktop\datn\Logo_Đại_học_Bách_Khoa_Hà_Nội.png"
        if os.path.isfile(logo_path):
            try:
                logo_bgr = cv2.imdecode(np.fromfile(logo_path, dtype=np.uint8), cv2.IMREAD_COLOR)
                if logo_bgr is not None:
                    logo_rgb = cv2.cvtColor(logo_bgr, cv2.COLOR_BGR2RGB)
                    logo_img = Image.fromarray(logo_rgb).resize((42, 42), Image.Resampling.LANCZOS)
                    self.logo_photo = ImageTk.PhotoImage(logo_img)
                    tk.Label(header, image=self.logo_photo, bg="#313244").pack(side="left", padx=(12, 8), pady=8)
            except Exception:
                pass

        tk.Label(
            header,
            text="STATOR DETECTION SYSTEM",
            font=self.font_header,
            bg="#313244",
            fg="#cdd6f4",
        ).pack(side="left", padx=8, pady=10)

        self.status_label = tk.Label(header, text="Sẵn sàng", font=self.font_body, bg="#313244", fg="#a6e3a1")
        self.status_label.pack(side="right", padx=20)

        main = tk.Frame(self.root, bg="#1e1e2e")
        main.pack(fill="both", expand=True, padx=10, pady=5)

        left_container = tk.Frame(main, bg="#1e1e2e", width=360)
        left_container.pack(side="left", fill="y", padx=(0, 10))
        left_container.pack_propagate(False)
        self._build_left_scrollable(left_container)

        center = tk.Frame(main, bg="#181825")
        center.pack(side="left", fill="both", expand=True)
        self._build_image_panel(center)

        right = tk.Frame(main, bg="#1e1e2e", width=360)
        right.pack(side="right", fill="y", padx=(10, 0))
        right.pack_propagate(False)
        self._build_result_panel(right)

    def _build_left_scrollable(self, parent):
        self.left_canvas = tk.Canvas(parent, bg="#1e1e2e", highlightthickness=0)
        left_scroll = tk.Scrollbar(parent, orient="vertical", command=self.left_canvas.yview)
        self.left_canvas.configure(yscrollcommand=left_scroll.set)

        left_scroll.pack(side="right", fill="y")
        self.left_canvas.pack(side="left", fill="both", expand=True)

        self.left_content = tk.Frame(self.left_canvas, bg="#1e1e2e")
        self.left_canvas_window = self.left_canvas.create_window((0, 0), window=self.left_content, anchor="nw")

        self.left_content.bind("<Configure>", self._on_left_content_configure)
        self.left_canvas.bind("<Configure>", self._on_left_canvas_configure)
        self.left_canvas.bind("<Enter>", self._bind_left_mousewheel)
        self.left_canvas.bind("<Leave>", self._unbind_left_mousewheel)

        self._build_left_panel(self.left_content)

    def _on_left_content_configure(self, _event=None):
        self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))

    def _on_left_canvas_configure(self, event):
        self.left_canvas.itemconfigure(self.left_canvas_window, width=event.width)

    def _bind_left_mousewheel(self, _event=None):
        self.left_canvas.bind_all("<MouseWheel>", self._on_left_mousewheel)

    def _unbind_left_mousewheel(self, _event=None):
        self.left_canvas.unbind_all("<MouseWheel>")

    def _on_left_mousewheel(self, event):
        self.left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _build_left_panel(self, parent):
        self._section_label(parent, "Nguồn dữ liệu")

        src_row = tk.Frame(parent, bg="#1e1e2e")
        src_row.pack(fill="x", padx=10, pady=(3, 2))
        tk.Label(src_row, text="Nguồn đầu vào:", bg="#1e1e2e", fg="#cdd6f4", font=self.font_body).pack(side="left")
        self.input_mode_combo = ttk.Combobox(src_row, values=["Ảnh đơn", "Thư mục ảnh", "Camera"], state="readonly", width=16)
        self.input_mode_combo.current(0)
        self.input_mode_combo.pack(side="right")
        self.input_mode_combo.bind("<<ComboboxSelected>>", self._on_input_mode_changed)

        self.source_action_btn = self._btn(parent, "Chọn ảnh", self._source_action, "#89b4fa")
        self.source_action_btn.pack(fill="x", padx=10, pady=(2, 6))

        btn_frame = tk.Frame(parent, bg="#1e1e2e")
        btn_frame.pack(fill="x", padx=10, pady=5)
        self._btn(btn_frame, "Chọn ảnh mẫu 0 độ", self._select_template, "#f9e2af").pack(fill="x", pady=3)
        self._btn(btn_frame, "Setting ảnh mẫu", self._open_template_setting, "#f5c2e7").pack(fill="x", pady=3)
        self._btn(btn_frame, "Xuất JSON", self._export_json, "#94e2d5").pack(fill="x", pady=3)
        self._btn(btn_frame, "Lưu ảnh kết quả", self._save_annotated_image, "#a6e3a1").pack(fill="x", pady=3)

        self._section_label(parent, "Điều hướng ảnh")
        nav = tk.Frame(parent, bg="#1e1e2e")
        nav.pack(fill="x", padx=10, pady=5)
        self._btn(nav, "Ảnh trước", self._prev_image, "#cba6f7").pack(side="left", expand=True, fill="x", padx=2)
        self._btn(nav, "Ảnh sau", self._next_image, "#cba6f7").pack(side="right", expand=True, fill="x", padx=2)

        self.img_counter = tk.Label(parent, text="0 / 0", bg="#1e1e2e", fg="#a6adc8", font=self.font_body)
        self.img_counter.pack()

        self._section_label(parent, "Tham số thuật toán")
        self._build_algo_groups(parent)

        self._on_input_mode_changed()

    def _build_algo_groups(self, parent):
        self.hough_body = self._create_collapsible_group(parent, "Thuật toán Hough Circle")
        self._hough_slider(self.hough_body, "expected_count", "Số stator kỳ vọng", "expected_count", 1, 60, 1)
        self._hough_slider(self.hough_body, "dp", "dp", "dp", 1.0, 3.0, 0.1)
        self._hough_slider(self.hough_body, "param1", "param1", "param1", 30, 300, 1)
        self._hough_slider(self.hough_body, "param2", "param2", "param2", 5, 150, 1)
        self._hough_slider(self.hough_body, "minRadius", "minRadius", "minRadius", 1, 300, 1)
        self._hough_slider(self.hough_body, "maxRadius", "maxRadius", "maxRadius", 1, 500, 1)
        self._hough_slider(self.hough_body, "minDist", "minDist", "minDist", 1, 400, 1)
        self._hough_slider(self.hough_body, "edge_score_threshold", "edge_score_threshold", "edge_score_threshold", 0.01, 1.0, 0.01)

        self.ls_body = self._create_collapsible_group(parent, "Thuật toán Least Squares Matching")
        self._sig_slider(self.ls_body, "smooth_kernel", "smooth_kernel", 1, 51, 2)
        self._angle_slider(self.ls_body, "reliability_mse_threshold", "reliability_mse_threshold", 0.01, 5.0, 0.01)

        row = tk.Frame(self.ls_body, bg="#313244")
        row.pack(fill="x", padx=8, pady=5)
        tk.Label(row, text="invalid_fill", bg="#313244", fg="#cdd6f4", font=self.font_small).pack(anchor="w")
        self.invalid_fill_var = tk.StringVar(value=str(CONFIG["signature"].get("invalid_fill", "nearest")))
        cmb = ttk.Combobox(row, state="readonly", values=["nearest", "zero"], textvariable=self.invalid_fill_var, width=12)
        cmb.pack(anchor="w", pady=(3, 0))
        cmb.bind("<<ComboboxSelected>>", lambda _e: self._update_invalid_fill())

    def _create_collapsible_group(self, parent, title):
        outer = tk.Frame(parent, bg="#1e1e2e")
        outer.pack(fill="x", padx=10, pady=(5, 0))

        header = tk.Frame(outer, bg="#45475a")
        header.pack(fill="x")
        body = tk.Frame(outer, bg="#313244")
        body.pack(fill="x")

        var = tk.BooleanVar(value=True)

        def toggle():
            if var.get():
                body.pack_forget()
                var.set(False)
                btn.configure(text="▶")
            else:
                body.pack(fill="x")
                var.set(True)
                btn.configure(text="▼")
            self.left_canvas.after(1, self._on_left_content_configure)

        btn = tk.Button(header, text="▼", command=toggle, width=2, bg="#45475a", fg="#cdd6f4", relief="flat")
        btn.pack(side="left", padx=4, pady=2)
        tk.Label(header, text=title, bg="#45475a", fg="#cdd6f4", font=(self.font_family, 9, "bold")).pack(side="left", pady=4)
        return body

    def _hough_slider(self, parent, var_name, label, key, min_v, max_v, step):
        if key == "expected_count":
            value = CONFIG["expected_count"]
        else:
            value = CONFIG["hough"][key]
        v = tk.DoubleVar(value=float(value))
        setattr(self, "var_{}".format(var_name), v)

        row = tk.Frame(parent, bg="#313244")
        row.pack(fill="x", padx=8, pady=4)
        tk.Label(row, text=label, bg="#313244", fg="#cdd6f4", font=self.font_small, anchor="w").pack(fill="x")

        def on_change(val):
            if key == "expected_count":
                CONFIG["expected_count"] = int(float(val))
            elif step < 1:
                CONFIG["hough"][key] = float(val)
            else:
                CONFIG["hough"][key] = int(float(val))

        tk.Scale(
            row,
            from_=min_v,
            to=max_v,
            orient="horizontal",
            resolution=step,
            variable=v,
            bg="#313244",
            fg="#cdd6f4",
            troughcolor="#45475a",
            highlightthickness=0,
            command=on_change,
        ).pack(fill="x")

    def _sig_slider(self, parent, key, label, min_v, max_v, step):
        v = tk.DoubleVar(value=float(CONFIG["signature"][key]))
        row = tk.Frame(parent, bg="#313244")
        row.pack(fill="x", padx=8, pady=4)
        tk.Label(row, text=label, bg="#313244", fg="#cdd6f4", font=self.font_small, anchor="w").pack(fill="x")

        def on_change(val):
            val_int = int(float(val))
            if key == "smooth_kernel" and val_int % 2 == 0:
                val_int += 1
                v.set(val_int)
            CONFIG["signature"][key] = val_int

        tk.Scale(
            row,
            from_=min_v,
            to=max_v,
            orient="horizontal",
            resolution=step,
            variable=v,
            bg="#313244",
            fg="#cdd6f4",
            troughcolor="#45475a",
            highlightthickness=0,
            command=on_change,
        ).pack(fill="x")

    def _angle_slider(self, parent, key, label, min_v, max_v, step):
        v = tk.DoubleVar(value=float(CONFIG["angle"][key]))
        row = tk.Frame(parent, bg="#313244")
        row.pack(fill="x", padx=8, pady=4)
        tk.Label(row, text=label, bg="#313244", fg="#cdd6f4", font=self.font_small, anchor="w").pack(fill="x")

        tk.Scale(
            row,
            from_=min_v,
            to=max_v,
            orient="horizontal",
            resolution=step,
            variable=v,
            bg="#313244",
            fg="#cdd6f4",
            troughcolor="#45475a",
            highlightthickness=0,
            command=lambda val: CONFIG["angle"].__setitem__(key, float(val)),
        ).pack(fill="x")

    def _update_invalid_fill(self):
        CONFIG["signature"]["invalid_fill"] = self.invalid_fill_var.get().strip()

    def _build_image_panel(self, parent):
        top = tk.Frame(parent, bg="#181825")
        top.pack(fill="x", pady=5, padx=8)
        tk.Label(top, text="Kết quả xử lý", bg="#181825", fg="#a6adc8", font=(self.font_family, 10, "bold")).pack(side="left")
        self.run_btn = self._btn(top, "▶ Run", self._run_processing, "#a6e3a1")
        self.run_btn.pack(side="right", padx=(6, 0))
        self.stop_btn = self._btn(top, "■ Stop", self._request_stop, "#f38ba8")
        self.stop_btn.pack(side="right")

        self.canvas = tk.Canvas(parent, bg="#181825", cursor="crosshair", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

    def _build_result_panel(self, parent):
        self._section_label(parent, "Kết quả phân tích")

        cols = ("ID", "Tâm X(px)", "Tâm Y(px)", "Bán kính", "Góc", "Score")
        self.tree = ttk.Treeview(parent, columns=cols, show="headings", height=8)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#313244", foreground="#cdd6f4", fieldbackground="#313244", rowheight=26)
        style.configure("Treeview.Heading", background="#45475a", foreground="#cdd6f4")
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=58, anchor="center")
        self.tree.pack(fill="x", padx=10, pady=5)

        self._section_label(parent, "Chi tiết")
        self.detail_text = tk.Text(parent, bg="#181825", fg="#cdd6f4", font=(self.font_family, 9), wrap="word", state="disabled", height=20)
        self.detail_text.pack(fill="both", expand=True, padx=10, pady=5)

    def _section_label(self, parent, text):
        tk.Label(parent, text=text, bg="#1e1e2e", fg="#89b4fa", font=(self.font_family, 9, "bold")).pack(anchor="w", padx=10, pady=(12, 2))

    def _btn(self, parent, text, command, color="#89b4fa"):
        return tk.Button(parent, text=text, command=command, bg="#313244", fg=color, activebackground="#45475a", activeforeground=color, font=self.font_body, relief="flat", cursor="hand2", padx=8, pady=7)

    def _set_status(self, text, color="#a6e3a1"):
        self.status_label.configure(text=text, fg=color)

    def _select_template(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh mẫu stator góc 0 độ",
            filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"), ("Tất cả", "*.*")],
        )
        if path:
            self.template_path = path
            self._set_status("Đã chọn ảnh mẫu 0 độ", "#89b4fa")

    def _on_input_mode_changed(self, _event=None):
        selected = self.input_mode_combo.get()
        if selected == "Ảnh đơn":
            self.input_mode = "single"
            self.source_action_btn.configure(text="Chọn ảnh")
            self._set_status("Sẵn sàng", "#a6e3a1")
        elif selected == "Thư mục ảnh":
            self.input_mode = "folder"
            self.source_action_btn.configure(text="Chọn thư mục")
            self._set_status("Sẵn sàng", "#a6e3a1")
        else:
            self.input_mode = "camera"
            self.source_action_btn.configure(text="Camera mode")
            self._set_status("Camera mode - trigger ngoài", "#f9e2af")

    def _source_action(self):
        if self.input_mode == "single":
            self._select_single_image()
        elif self.input_mode == "folder":
            self._select_folder()
        else:
            self._set_status("Camera mode - trigger ngoài", "#f9e2af")

    def _select_single_image(self):
        path = filedialog.askopenfilename(
            title="Chọn ảnh stator",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        self.single_image_path = path
        self.image_list = [path]
        self.current_image_idx = 0
        self.img_counter.configure(text="1 / 1")
        self._set_status("Đã chọn ảnh: {}".format(os.path.basename(path)), "#89b4fa")

    def _select_folder(self):
        folder = filedialog.askdirectory(title="Chọn thư mục ảnh")
        if not folder:
            return
        supported = {".png", ".jpg", ".jpeg", ".bmp"}
        images = []
        for name in sorted(os.listdir(folder)):
            full = os.path.join(folder, name)
            if os.path.isfile(full) and os.path.splitext(name)[1].lower() in supported:
                images.append(full)

        self.folder_path = folder
        self.folder_images = images
        self.current_folder_index = 0
        self.image_list = list(images)
        self.current_image_idx = 0
        self.img_counter.configure(text="0 / {}".format(len(images)) if images else "0 / 0")

        if not images:
            self._set_status("Thư mục không có ảnh hợp lệ", "#f38ba8")
            messagebox.showwarning("Thông báo", "Thư mục không có ảnh hợp lệ (.png, .jpg, .jpeg, .bmp).")
            return
        self._set_status("Đã chọn thư mục: {} ảnh".format(len(images)), "#89b4fa")

    def _prev_image(self):
        if not self.image_list:
            return
        self.current_image_idx = (self.current_image_idx - 1) % len(self.image_list)
        self._process_and_display(self.image_list[self.current_image_idx], self.current_image_idx + 1, len(self.image_list))

    def _next_image(self):
        if not self.image_list:
            return
        self.current_image_idx = (self.current_image_idx + 1) % len(self.image_list)
        self._process_and_display(self.image_list[self.current_image_idx], self.current_image_idx + 1, len(self.image_list))

    def _run_processing(self):
        if self.is_running:
            return

        if self.input_mode == "camera":
            self._set_status("Camera mode - trigger ngoài", "#f9e2af")
            messagebox.showinfo("Thông báo", "Chế độ Camera sẽ được bổ sung sau. Camera sử dụng trigger ngoài.")
            return

        if not self.template_path:
            messagebox.showwarning("Thông báo", "Hãy chọn ảnh mẫu 0 độ trước khi xử lý.")
            return

        self.is_running = True
        self.stop_requested = False

        if self.input_mode == "single":
            if not self.single_image_path:
                self.is_running = False
                messagebox.showwarning("Thông báo", "Chưa chọn ảnh đơn.")
                return
            self.image_list = [self.single_image_path]
            self.current_image_idx = 0
            self._process_and_display(self.single_image_path, 1, 1)
            self.is_running = False
            self._set_status("Hoàn thành", "#a6e3a1")
            return

        if not self.folder_images:
            self.is_running = False
            messagebox.showwarning("Thông báo", "Chưa chọn thư mục ảnh hoặc thư mục không có ảnh hợp lệ.")
            return

        self.current_folder_index = 0
        self._run_next_folder_image()

    def _run_next_folder_image(self):
        total = len(self.folder_images)
        if self.current_folder_index >= total:
            self.is_running = False
            self._set_status("Hoàn thành", "#a6e3a1")
            return

        idx = self.current_folder_index
        path = self.folder_images[idx]
        self.current_image_idx = idx
        self._set_status("Đang xử lý ảnh {}/{}".format(idx + 1, total), "#f9e2af")
        ok = self._process_and_display(path, idx + 1, total, keep_status=True)
        self.current_folder_index += 1

        if not ok:
            self.is_running = False
            return

        if self.stop_requested:
            self.is_running = False
            self._set_status("Đã dừng", "#f38ba8")
            return

        self.root.after(20, self._run_next_folder_image)

    def _request_stop(self):
        self.stop_requested = True
        if self.is_running:
            self._set_status("Yêu cầu dừng...", "#f9e2af")

    def _process_and_display(self, path, index=1, total=1, keep_status=False):
        self.img_counter.configure(text="{} / {}".format(index, total))
        if not keep_status:
            self._set_status("Đang xử lý...", "#f9e2af")
        self.root.update_idletasks()

        t0 = time.time()
        annotated, results = process_single_image(path, self.template_path)
        if annotated is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh input/template")
            self._set_status("Không thể đọc ảnh", "#f38ba8")
            return False

        self.current_results = results
        self.last_annotated = annotated.copy()
        self._display_image(annotated)
        self._update_results_panel(results, path)
        self._set_status("Xong | {} stator | {:.2f}s".format(len(results), time.time() - t0), "#a6e3a1")
        return True

    def _display_image(self, cv_image):
        canvas_w = max(2, self.canvas.winfo_width())
        canvas_h = max(2, self.canvas.winfo_height())
        if canvas_w < 10 or canvas_h < 10:
            canvas_w, canvas_h = 850, 600

        img_h, img_w = cv_image.shape[:2]
        scale = min(float(canvas_w) / float(img_w), float(canvas_h) / float(img_h))
        new_w = max(1, int(img_w * scale))
        new_h = max(1, int(img_h * scale))
        resized = cv2.resize(cv_image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        self.display_photo = ImageTk.PhotoImage(Image.fromarray(rgb))

        self.canvas.delete("all")
        ox = (canvas_w - new_w) // 2
        oy = (canvas_h - new_h) // 2
        self.canvas.create_image(ox, oy, anchor="nw", image=self.display_photo)

    def _update_results_panel(self, results, image_path):
        for item in self.tree.get_children():
            self.tree.delete(item)

        for r in results:
            cx, cy = r["center_px"]
            angle = r["rotation_angle_deg"]
            angle_text = "{:.1f}".format(angle) if angle is not None else "N/A"
            score_val = r.get("least_squares_error", r.get("score", float("inf")))
            self.tree.insert("", "end", values=(r["stator_id"], cx, cy, r["radius_px"], angle_text, "{:.6f}".format(score_val)))

        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("end", "Ảnh: {}\n".format(os.path.basename(image_path)))
        self.detail_text.insert("end", "Số stator phát hiện: {}\n\n".format(len(results)))
        for r in results:
            cx, cy = r["center_px"]
            angle = r["rotation_angle_deg"]
            txt = "{:.2f} deg".format(angle) if angle is not None else "N/A"
            score_val = r.get("least_squares_error", r.get("score", float("inf")))
            self.detail_text.insert(
                "end",
                "STATOR #{}\n  Tâm: X={}, Y={}\n  Bán kính: {} px\n  Góc xoay: {}\n  Score: {:.6f}\n\n".format(
                    r["stator_id"], cx, cy, r["radius_px"], txt, score_val
                ),
            )
        self.detail_text.configure(state="disabled")

    def _export_json(self):
        if not self.current_results:
            messagebox.showwarning("Thông báo", "Chưa có kết quả để xuất.")
            return

        save_path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")], initialfile="stator_results.json")
        if not save_path:
            return

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(self.current_results, f, ensure_ascii=False, indent=2)
        messagebox.showinfo("Thành công", "Đã xuất kết quả:\n{}".format(save_path))

    def _save_annotated_image(self):
        if self.last_annotated is None:
            messagebox.showwarning("Thông báo", "Chưa có ảnh kết quả để lưu.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Lưu ảnh kết quả",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")],
            initialfile="stator_annotated.png",
        )
        if not save_path:
            return

        ok = cv2.imwrite(save_path, self.last_annotated)
        if not ok:
            messagebox.showerror("Lỗi", "Không thể lưu ảnh kết quả.")
            return

        messagebox.showinfo("Thành công", "Đã lưu ảnh kết quả:\n{}".format(save_path))

    def _read_image_unicode(self, path):
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def _rotate_image(self, image, angle_deg, center_xy):
        h, w = image.shape[:2]
        m = cv2.getRotationMatrix2D((float(center_xy[0]), float(center_xy[1])), float(angle_deg), 1.0)
        return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _draw_template_axes(self, image, center_xy):
        out = image.copy()
        h, w = out.shape[:2]
        cx = int(np.clip(center_xy[0], 0, w - 1))
        cy = int(np.clip(center_xy[1], 0, h - 1))
        margin = 16

        x_right = w - margin
        x_left = margin
        y_down = h - margin
        y_up = margin

        color_ox = (255, 0, 0)
        color_other = (0, 255, 255)

        cv2.arrowedLine(out, (cx, cy), (x_right, cy), color_ox, 3, tipLength=0.03)
        cv2.arrowedLine(out, (cx, cy), (cx, y_down), color_other, 3, tipLength=0.03)
        cv2.arrowedLine(out, (cx, cy), (x_left, cy), color_other, 3, tipLength=0.03)
        cv2.arrowedLine(out, (cx, cy), (cx, y_up), color_other, 3, tipLength=0.03)
        cv2.circle(out, (cx, cy), 6, (0, 0, 255), -1)

        cv2.putText(out, "Ox", (x_right - 40, cy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_ox, 2)
        cv2.putText(out, "Oy", (cx + 8, y_up + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_other, 2)

        return out

    def _render_template_setting_canvas(self):
        if not hasattr(self, "_tpl_canvas") or self._tpl_canvas is None:
            return
        preview = self._draw_template_axes(self._tpl_rotated, self._tpl_center)
        rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        self._tpl_photo = ImageTk.PhotoImage(pil)
        self._tpl_canvas.delete("all")
        self._tpl_canvas.create_image(0, 0, anchor="nw", image=self._tpl_photo)
        self._tpl_canvas.config(scrollregion=(0, 0, pil.width, pil.height))
        self._tpl_info_var.set(
            "Tâm mẫu: ({}, {}) | Góc hiện tại: {:+.1f}°".format(
                int(self._tpl_center[0]), int(self._tpl_center[1]), float(self._tpl_total_angle)
            )
        )

    def _on_template_canvas_click(self, event):
        x = int(self._tpl_canvas.canvasx(event.x))
        y = int(self._tpl_canvas.canvasy(event.y))
        h, w = self._tpl_rotated.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            self._tpl_center = (x, y)
            self._render_template_setting_canvas()

    def _rotate_template_step(self, delta_angle):
        self._tpl_rotated = self._rotate_image(self._tpl_rotated, delta_angle, self._tpl_center)
        self._tpl_total_angle += float(delta_angle)
        self._tpl_angle_slider_var.set(float(self._tpl_total_angle))
        self._render_template_setting_canvas()

    def _on_template_slider(self, value):
        target = float(value)
        delta = target - float(self._tpl_total_angle)
        if abs(delta) < 1e-9:
            return
        self._tpl_rotated = self._rotate_image(self._tpl_rotated, delta, self._tpl_center)
        self._tpl_total_angle = target
        self._render_template_setting_canvas()

    def _save_template_as_zero_deg(self):
        if self._tpl_rotated is None:
            return

        if self.template_path and os.path.isfile(self.template_path):
            save_path = self.template_path
        else:
            save_path = filedialog.asksaveasfilename(
                title="Lưu ảnh mẫu 0 độ",
                defaultextension=".png",
                filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg *.jpeg")],
                initialfile="template_0deg_saved.png",
            )
            if not save_path:
                return

        ok = cv2.imwrite(save_path, self._tpl_rotated)
        if not ok:
            messagebox.showerror("Lỗi", "Không thể lưu ảnh mẫu.")
            return

        self.template_path = save_path
        self._set_status("Đã cập nhật template 0 độ", "#a6e3a1")
        messagebox.showinfo("Thành công", "Đã lưu ảnh mẫu 0 độ:\n{}".format(save_path))

    def _open_template_setting(self):
        if not self.template_path:
            self._select_template()
            if not self.template_path:
                return

        img = self._read_image_unicode(self.template_path)
        if img is None:
            messagebox.showerror("Lỗi", "Không thể đọc ảnh template.")
            return

        h, w = img.shape[:2]
        self._tpl_rotated = img.copy()
        self._tpl_center = (w // 2, h // 2)
        self._tpl_total_angle = 0.0

        win = tk.Toplevel(self.root)
        win.title("Setting ảnh mẫu")
        win.geometry("1120x820")
        win.configure(bg="#1e1e2e")

        top = tk.Frame(win, bg="#1e1e2e")
        top.pack(fill="x", padx=10, pady=(10, 6))

        self._btn(top, "Chọn ảnh mẫu", self._select_template_and_reload_setting, "#89b4fa").pack(side="left", padx=3)
        self._btn(top, "Xoay trái", lambda: self._rotate_template_step(-1.0), "#f9e2af").pack(side="left", padx=3)
        self._btn(top, "Xoay phải", lambda: self._rotate_template_step(1.0), "#f9e2af").pack(side="left", padx=3)
        self._btn(top, "Lưu ảnh mẫu", self._save_template_as_zero_deg, "#a6e3a1").pack(side="right", padx=3)
        self._btn(top, "Đóng", win.destroy, "#f38ba8").pack(side="right", padx=3)

        self._tpl_info_var = tk.StringVar(value="")
        tk.Label(win, textvariable=self._tpl_info_var, bg="#1e1e2e", fg="#cdd6f4", font=("Arial", 11, "bold")).pack(anchor="w", padx=12, pady=(0, 6))

        self._tpl_angle_slider_var = tk.DoubleVar(value=0.0)
        slider_row = tk.Frame(win, bg="#1e1e2e")
        slider_row.pack(fill="x", padx=12, pady=(0, 6))
        tk.Label(slider_row, text="Góc xoay ảnh mẫu", bg="#1e1e2e", fg="#cdd6f4", font=("Arial", 10)).pack(anchor="w")
        tk.Scale(
            slider_row,
            from_=-180,
            to=180,
            orient="horizontal",
            variable=self._tpl_angle_slider_var,
            resolution=1,
            bg="#1e1e2e",
            fg="#cdd6f4",
            troughcolor="#45475a",
            highlightthickness=0,
            command=self._on_template_slider,
        ).pack(fill="x")

        container = tk.Frame(win, bg="#1e1e2e")
        container.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        x_scroll = tk.Scrollbar(container, orient="horizontal")
        y_scroll = tk.Scrollbar(container, orient="vertical")
        self._tpl_canvas = tk.Canvas(container, bg="#11111b", xscrollcommand=x_scroll.set, yscrollcommand=y_scroll.set, highlightthickness=0, cursor="crosshair")
        x_scroll.config(command=self._tpl_canvas.xview)
        y_scroll.config(command=self._tpl_canvas.yview)
        x_scroll.pack(side="bottom", fill="x")
        y_scroll.pack(side="right", fill="y")
        self._tpl_canvas.pack(side="left", fill="both", expand=True)
        self._tpl_canvas.bind("<Button-1>", self._on_template_canvas_click)

        self._setting_window = win
        self._render_template_setting_canvas()

    def _select_template_and_reload_setting(self):
        old = self.template_path
        self._select_template()
        if not self.template_path or self.template_path == old:
            return
        img = self._read_image_unicode(self.template_path)
        if img is None:
            return
        h, w = img.shape[:2]
        self._tpl_rotated = img.copy()
        self._tpl_center = (w // 2, h // 2)
        self._tpl_total_angle = 0.0
        self._tpl_angle_slider_var.set(0.0)
        self._render_template_setting_canvas()


def main():
    root = tk.Tk()
    StatorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
