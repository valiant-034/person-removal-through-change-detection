import matplotlib.pyplot as plt
import image_reader as ir

def plot_frames(frames: list, num_frames: int, save_name: str) -> None:
    total_frames = min(num_frames, len(frames))
    cols = 5 

    rows = (total_frames + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes = axes.flatten()

    for i in range(rows * cols):
        if i < total_frames:
            axes[i].imshow(frames[i], cmap='gray')
            axes[i].set_title(f"Frame {i}", fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()
    plt.savefig(save_name, format="pdf")
    plt.close(fig)
    print("Saved as", save_name ,".pdf")



# frames = ir.read_frames("pic1")
# plot_frames(frames, num_frames=10, save_name="report.pdf")
