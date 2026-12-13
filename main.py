import asyncio
import json
import sys
import threading
from PySide6.QtCore import Qt, Signal, QObject
from PySide6.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTextEdit,
    QLineEdit,
    QPushButton,
    QLabel,
    QCheckBox,
    QFrame,
)
from resolve_mcp_client import DirectResolveMCP
from mlx_orchestrator import MLXResolveAgent


class WorkerSignals(QObject):
    chat_append = Signal(str, str)
    status_update = Signal(str)
    request_approval = Signal(str, str)
    connected = Signal(int)


class ResolveMLXWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ResolveMLX Direct Chat")
        self.resize(460, 680)

        self.signals = WorkerSignals()
        self.mcp = DirectResolveMCP()
        self.agent = MLXResolveAgent(self.mcp)

        self._approval_event = threading.Event()
        self._approval_result = False

        self.loop = asyncio.new_event_loop()
        self.bg_thread = threading.Thread(target=self._run_loop, daemon=True)
        self.bg_thread.start()

        self._build_ui()
        self._wire_signals()

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _build_ui(self):
        self.setStyleSheet("""
            QWidget { background-color: #18181b; color: #f4f4f5; font-family: -apple-system, sans-serif; font-size: 13px; }
            QLineEdit, QTextEdit { background-color: #27272a; border: 1px solid #3f3f46; border-radius: 6px; padding: 6px; }
            QPushButton { background-color: #3b82f6; color: white; border: none; border-radius: 6px; padding: 7px 14px; font-weight: 600; }
            QPushButton:hover { background-color: #2563eb; }
            QPushButton#danger { background-color: #ef4444; }
            QPushButton#approve { background-color: #10b981; }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # Connection bar
        conn_row = QHBoxLayout()
        self.endpoint_input = QLineEdit("http://localhost:1234/v1")
        self.endpoint_input.setPlaceholderText("MLX Endpoint (e.g. http://localhost:1234/v1)")
        self.model_input = QLineEdit("qwen3-8b-mlx")
        self.model_input.setPlaceholderText("Model ID")
        self.connect_btn = QPushButton("Connect Resolve")
        conn_row.addWidget(self.endpoint_input, 2)
        conn_row.addWidget(self.model_input, 1)
        conn_row.addWidget(self.connect_btn)
        layout.addLayout(conn_row)

        # Always-on-top toggle + status
        top_row = QHBoxLayout()
        self.status_label = QLabel("Status: Not connected (Open Resolve Studio first)")
        self.status_label.setStyleSheet("color: #a1a1aa; font-size: 12px;")
        self.pin_checkbox = QCheckBox("Float on Top")
        self.pin_checkbox.toggled.connect(self._toggle_pin)
        top_row.addWidget(self.status_label, 1)
        top_row.addWidget(self.pin_checkbox)
        layout.addLayout(top_row)

        # Chat history
        self.chat_view = QTextEdit()
        self.chat_view.setReadOnly(True)
        layout.addWidget(self.chat_view, 1)

        # Script / Tool Approval Panel (hidden until tool call)
        self.approval_frame = QFrame()
        self.approval_frame.setStyleSheet("QFrame { background-color: #27272a; border: 1px solid #f59e0b; border-radius: 8px; padding: 6px; }")
        app_layout = QVBoxLayout(self.approval_frame)
        self.approval_title = QLabel("Approve Resolve Action?")
        self.approval_title.setStyleSheet("color: #fbbf24; font-weight: bold;")
        self.approval_code = QTextEdit()
        self.approval_code.setReadOnly(True)
        self.approval_code.setMaximumHeight(130)
        self.approval_code.setStyleSheet("font-family: Menlo, monospace; font-size: 11px; background-color: #18181b;")
        btn_row = QHBoxLayout()
        self.approve_btn = QPushButton("Run in Resolve")
        self.approve_btn.setObjectName("approve")
        self.reject_btn = QPushButton("Cancel")
        self.reject_btn.setObjectName("danger")
        btn_row.addWidget(self.approve_btn)
        btn_row.addWidget(self.reject_btn)
        app_layout.addWidget(self.approval_title)
        app_layout.addWidget(self.approval_code)
        app_layout.addLayout(btn_row)
        self.approval_frame.hide()
        layout.addWidget(self.approval_frame)

        # Input box
        input_row = QHBoxLayout()
        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText("Ask Resolve to organize bins, add markers, or cut clips...")
        self.send_btn = QPushButton("Send")
        input_row.addWidget(self.prompt_input, 1)
        input_row.addWidget(self.send_btn)
        layout.addLayout(input_row)

    def _wire_signals(self):
        self.connect_btn.clicked.connect(self._on_connect)
        self.send_btn.clicked.connect(self._on_send)
        self.prompt_input.returnPressed.connect(self._on_send)
        self.approve_btn.clicked.connect(lambda: self._resolve_approval(True))
        self.reject_btn.clicked.connect(lambda: self._resolve_approval(False))

        self.signals.chat_append.connect(self._append_message)
        self.signals.status_update.connect(lambda s: self.status_label.setText(f"Status: {s}"))
        self.signals.request_approval.connect(self._show_approval_box)
        self.signals.connected.connect(
            lambda count: self._append_message("System", f"Connected directly to ResolveMCP ({count} tools loaded).")
        )

    def _toggle_pin(self, checked: bool):
        self.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        self.show()

    def _append_message(self, sender: str, text: str):
        color = "#60a5fa" if sender == "You" else ("#34d399" if sender == "MLX" else "#a1a1aa")
        self.chat_view.append(f"<b style='color:{color};'>{sender}:</b> {text}<br>")

    def _on_connect(self):
        self.agent.update_endpoint(self.endpoint_input.text().strip(), self.model_input.text().strip())
        self.signals.status_update.emit("Connecting to ResolveMCP...")

        async def do_connect():
            try:
                tools = await self.mcp.connect()
                self.signals.status_update.emit(f"Connected ({len(tools)} tools)")
                self.signals.connected.emit(len(tools))
            except Exception as exc:
                self.signals.status_update.emit("Connection failed")
                self.signals.chat_append.emit("Error", str(exc))

        asyncio.run_coroutine_threadsafe(do_connect(), self.loop)

    def _on_send(self):
        text = self.prompt_input.text().strip()
        if not text:
            return
        self.prompt_input.clear()
        self._append_message("You", text)
        self.agent.update_endpoint(self.endpoint_input.text().strip(), self.model_input.text().strip())

        async def approve_cb(tool_name: str, args: dict) -> bool:
            self._approval_event.clear()
            pretty_args = json.dumps(args, indent=2)
            self.signals.request_approval.emit(tool_name, pretty_args)
            await asyncio.to_thread(self._approval_event.wait)
            return self._approval_result

        async def run_chat():
            try:
                reply = await self.agent.run_turn(
                    text,
                    approve_callback=approve_cb,
                    status_callback=self.signals.status_update.emit,
                )
                self.signals.chat_append.emit("MLX", reply)
                self.signals.status_update.emit("Ready")
            except Exception as exc:
                self.signals.chat_append.emit("Error", str(exc))
                self.signals.status_update.emit("Error")

        asyncio.run_coroutine_threadsafe(run_chat(), self.loop)

    def _show_approval_box(self, tool_name: str, pretty_args: str):
        self.approval_title.setText(f"Approve Resolve Tool: {tool_name}")
        self.approval_code.setPlainText(pretty_args)
        self.approval_frame.show()

    def _resolve_approval(self, approved: bool):
        self._approval_result = approved
        self.approval_frame.hide()
        self._approval_event.set()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = ResolveMLXWindow()
    win.show()
    sys.exit(app.exec())
