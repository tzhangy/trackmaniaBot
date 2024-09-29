import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from NN import TrackmaniaAI  # Import the TrackmaniaAI class from NN.py

class TrackmaniaAIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Trackmania AI Training")

        self.ai = None
        self.stop_event = threading.Event()  # Event to signal stopping
        self.stats_window = None  # Reference to the stats window
        self.rewards = []  # List to track rewards

        self.create_widgets()

    def create_widgets(self):
        font = ("Comic Sans MS", 14)  # Change font to Comic Sans MS
        padding = 20  # Increase padding

        self.start_button = tk.Button(self.root, text="Start Training", command=self.start_training, font=font, padx=padding, pady=padding)
        self.start_button.pack(pady=10)

        self.stop_button = tk.Button(self.root, text="Stop Training", command=self.stop_training, font=font, padx=padding, pady=padding)
        self.stop_button.pack(pady=10)

        self.load_button = tk.Button(self.root, text="Load State", command=self.load_state, font=font, padx=padding, pady=padding)
        self.load_button.pack(pady=10)

        self.save_button = tk.Button(self.root, text="Save State", command=self.save_state, font=font, padx=padding, pady=padding)
        self.save_button.pack(pady=10)

        self.stats_button = tk.Button(self.root, text="Show Stats", command=self.show_stats, font=font, padx=padding, pady=padding)
        self.stats_button.pack(pady=10)

        self.progress_label = tk.Label(self.root, text="Progress: 0/0", font=font, padx=padding, pady=padding)
        self.progress_label.pack(pady=10)

    def start_training(self):
        num_episodes = 100  # You can make this configurable
        save_interval = 10  # You can make this configurable

        if self.ai is None:
            input_size = 10  # 9 distances + 1 speed
            output_size = 6  # 0: No action, 1: Left, 2: Right, 3: Accelerate, 4: Left + Accelerate, 5: Right + Accelerate
            self.ai = TrackmaniaAI(input_size, output_size)

        self.stop_event.clear()  # Clear the stop event before starting
        threading.Thread(target=self.ai.train, args=(num_episodes, save_interval, None, self.update_progress, self.stop_event)).start()

    def stop_training(self):
        self.stop_event.set()  # Signal the training thread to stop

    def load_state(self):
        filename = filedialog.askopenfilename(title="Select State File", filetypes=(("Pickle files", "*.pkl"), ("All files", "*.*")))
        if filename:
            if self.ai is None:
                input_size = 10
                output_size = 6
                self.ai = TrackmaniaAI(input_size, output_size)
            self.ai.load_state(filename)
            messagebox.showinfo("Load State", f"State loaded from {filename}")

    def save_state(self):
        if self.ai:
            filename = filedialog.asksaveasfilename(defaultextension=".pkl", filetypes=(("Pickle files", "*.pkl"), ("All files", "*.*")))
            if filename:
                self.ai.save_state(filename)
                messagebox.showinfo("Save State", f"State saved to {filename}")
        else:
            messagebox.showwarning("Save State", "No AI instance to save.")

    def show_stats(self):
        if self.stats_window is None or not tk.Toplevel.winfo_exists(self.stats_window):
            self.stats_window = tk.Toplevel(self.root)
            self.stats_window.title("Training Stats")

            self.stats_text = tk.Text(self.stats_window, wrap=tk.WORD, font=("Comic Sans MS", 12))
            self.stats_text.pack(expand=True, fill=tk.BOTH)

            self.plot_graph()
        else:
            self.stats_window.lift()

    def plot_graph(self):
        fig, ax = plt.subplots()
        ax.plot(range(1, len(self.rewards) + 1), self.rewards, label='Reward')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Reward')
        ax.set_title('Reward vs Episode')
        ax.legend()

        canvas = FigureCanvasTkAgg(fig, master=self.stats_window)
        canvas.draw()
        canvas.get_tk_widget().pack(expand=True, fill=tk.BOTH)

    def update_progress(self, episode, total_episodes, total_reward, epsilon):
        self.progress_label.config(text=f"Progress: {episode}/{total_episodes}, Reward: {total_reward:.2f}, Epsilon: {epsilon:.2f}")
        self.root.update_idletasks()
        self.rewards.append(total_reward)  # Track rewards
        if self.stats_window and tk.Toplevel.winfo_exists(self.stats_window):
            self.stats_text.insert(tk.END, f"Episode {episode}/{total_episodes}, Reward: {total_reward:.2f}, Epsilon: {epsilon:.2f}\n")
            self.stats_text.see(tk.END)
            self.plot_graph()  # Update graph

if __name__ == "__main__":
    root = tk.Tk()
    app = TrackmaniaAIApp(root)
    root.mainloop()