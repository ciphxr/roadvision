"""Tkinter UI for storing API keys in the operating system credential vault."""
import os
import tkinter as tk
from tkinter import messagebox, ttk

import credentials


class ApiKeyManager:
    def __init__(self, root):
        self.root = root
        root.title("RoadVision API Key Manager")
        root.resizable(False, False)

        frame = ttk.Frame(root, padding=18)
        frame.grid(sticky="nsew")
        ttk.Label(frame, text="Manage API keys", font=("", 14, "bold")).grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, 12))

        self.entries = {}
        self.statuses = {}
        for row, (service, label) in enumerate(
                (("roboflow", "Roboflow"), ("carto", "CARTO")), start=1):
            ttk.Label(frame, text=f"{label} API key").grid(row=row, column=0, sticky="w", padx=(0, 8))
            entry = ttk.Entry(frame, show="*", width=38)
            entry.grid(row=row, column=1, sticky="ew", padx=(0, 8))
            self.entries[service] = entry
            ttk.Button(frame, text="Save", command=lambda name=service: self.save(name)).grid(
                row=row, column=2, padx=(0, 4))
            ttk.Button(frame, text="Remove", command=lambda name=service: self.remove(name)).grid(
                row=row, column=3)
            status = tk.StringVar()
            self.statuses[service] = status
            ttk.Label(frame, textvariable=status).grid(row=row + 2, column=0, columnspan=4, sticky="w")

        ttk.Label(
            frame,
            text=("Keys are saved in the OS credential vault, not in project files. "
                  "Restart RoadVision after changes. Environment variables take precedence. "
                  "CARTO keys are sent to browsers for map tiles."),
            wraplength=460,
        ).grid(row=5, column=0, columnspan=4, sticky="w", pady=(14, 0))
        self.refresh_status()

    def refresh_status(self):
        for service, status in self.statuses.items():
            saved = credentials.get_stored_api_key(service) is not None
            env_name = credentials.ENVIRONMENT_KEYS[service]
            if os.environ.get(env_name):
                text = "Environment variable overrides stored key."
            else:
                text = "Key saved in OS credential vault." if saved else "No key saved."
            status.set(text)

    def save(self, service):
        try:
            credentials.save_api_key(service, self.entries[service].get())
            self.entries[service].delete(0, tk.END)
            self.refresh_status()
            messagebox.showinfo("API key saved", f"{service.title()} key saved in the OS credential vault.")
        except Exception as exc:
            messagebox.showerror("Could not save API key", str(exc))

    def remove(self, service):
        if not messagebox.askyesno("Remove API key", f"Remove the saved {service.title()} key?"):
            return
        try:
            credentials.delete_api_key(service)
            self.entries[service].delete(0, tk.END)
            self.refresh_status()
            messagebox.showinfo("API key removed", f"Saved {service.title()} key removed.")
        except Exception as exc:
            messagebox.showerror("Could not remove API key", str(exc))


def main():
    root = tk.Tk()
    try:
        ApiKeyManager(root)
    except Exception as exc:
        messagebox.showerror("Credential store unavailable", str(exc), parent=root)
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
