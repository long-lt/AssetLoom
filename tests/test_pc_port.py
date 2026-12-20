import socket
import subprocess
import sys
import unittest


class PortContractTest(unittest.TestCase):
    def invoke(self, *args):
        return subprocess.run([sys.executable, "-m", "prototype.webapp", *args],
                              capture_output=True, text=True, timeout=25)

    def test_cli_refuses_random_port(self):
        result = self.invoke("--port", "0")
        self.assertEqual(result.returncode, 2)
        self.assertIn("1..65535", result.stderr)

    def test_busy_port_reports_error_without_fallback(self):
        with socket.socket() as sock:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            result = self.invoke("--port", str(port))
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"Port {port}", result.stderr)
        self.assertIn("No fallback port", result.stderr)
