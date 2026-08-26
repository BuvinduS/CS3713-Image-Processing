# %% [markdown]
# ## Histogram Specification matching

# %%
# Imports
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# %% [markdown]
# #### Functions

# %%


def calculate_histogram(image):
    histogram = np.bincount(
        image.flatten(),
        minlength=256
    )

    return histogram


def calculate_pdf(histogram, image):
    pdf = histogram / image.size
    return pdf


def calculate_cdf(pdf):
    return np.cumsum(pdf)


def histogram_match(test_image, reference_cdf):

    # Calculate histogram of test image
    test_hist = calculate_histogram(test_image)

    # Calculate PDF
    test_pdf = test_hist / test_image.size

    # Calculate CDF
    test_cdf = np.cumsum(test_pdf)

    # Create lookup table
    mapping = np.zeros(256, dtype=np.uint8)

    # Find corresponding reference grey level
    for grey_level in range(256):

        # Difference between current test CDF
        # and every value in the reference CDF
        difference = np.abs(reference_cdf - test_cdf[grey_level])

        # Find the reference grey level
        # with the smallest difference
        mapping[grey_level] = np.argmin(difference)

    # Apply mapping to every pixel
    matched_image = mapping[test_image]

    return matched_image


def plot_pdf_cdf(pdf, cdf, title, filename):

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # PDF
    axes[0].bar(
        range(256),
        pdf,
        width=1
    )

    axes[0].set_title("PDF")
    axes[0].set_xlabel("Grey Level")
    axes[0].set_ylabel("Probability")
    axes[0].set_xlim(0, 255)

    # CDF
    axes[1].plot(
        range(256),
        cdf
    )

    axes[1].set_title("CDF")
    axes[1].set_xlabel("Grey Level")
    axes[1].set_ylabel("Cumulative Probability")
    axes[1].set_xlim(0, 255)
    axes[1].set_ylim(0, 1)

    fig.suptitle(title)
    plt.tight_layout()

    plt.savefig(filename, dpi=300)
    plt.show()


# %%
# Load original images
reference_original = Image.open("ref_230626F.avif")
test_original = Image.open("test_230626F.avif")

# Convert to grayscale
reference_gray = reference_original.convert("L")
test_gray = test_original.convert("L")

# Convert grayscale images to NumPy arrays
reference = np.array(reference_gray)
test = np.array(test_gray)

print("Reference shape:", reference.shape)
print("Test shape:", test.shape)

# %%
# Display side by side
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].imshow(reference_original)
axes[0, 0].set_title("Reference - Original")
axes[0, 0].axis("off")

axes[0, 1].imshow(test_original)
axes[0, 1].set_title("Test - Original")
axes[0, 1].axis("off")

axes[1, 0].imshow(reference, cmap="gray")
axes[1, 0].set_title("Reference - Grayscale")
axes[1, 0].axis("off")

axes[1, 1].imshow(test, cmap="gray")
axes[1, 1].set_title("Test - Grayscale")
axes[1, 1].axis("off")

plt.tight_layout()
plt.show()

# %%
# Calculate Histograms
reference_hist = calculate_histogram(reference)
test_hist = calculate_histogram(test)

# Calculate PDF
reference_pdf = calculate_pdf(reference_hist, reference)
test_pdf = calculate_pdf(test_hist, test)

# Calculate CDF
reference_cdf = calculate_cdf(reference_pdf)
test_cdf = calculate_cdf(test_pdf)

print("Reference PDF sum:", np.sum(reference_pdf))
print("Test PDF sum:", np.sum(test_pdf))

print("Reference CDF final value:", reference_cdf[-1])
print("Test CDF final value:", test_cdf[-1])

# %% [markdown]
# ### Apply Histogram Mapping

# %%
matched = histogram_match(test, reference_cdf)

print("Matched image shape:", matched.shape)

# Save mapped Image
Image.fromarray(matched).save("matched.png")

# %% [markdown]
# ### Processed Images PDF and CDF

# %%
matched_hist = calculate_histogram(matched)

matched_pdf = matched_hist / matched.size

matched_cdf = np.cumsum(matched_pdf)

# %% [markdown]
# ### Plot reference PDF and CDF

# %%
plot_pdf_cdf(
    reference_pdf,
    reference_cdf,
    "Reference Image PDF and CDF",
    "rhist_230626F.png"
)

# %% [markdown]
# ### Plot Processed PDF and CDF

# %%
plot_pdf_cdf(
    matched_pdf,
    matched_cdf,
    "Processed Test Image PDF and CDF",
    "thist_230626F.png"
)
