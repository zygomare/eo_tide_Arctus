# ====== IMPORTS ======
import odc.stac
import pystac_client
import planetary_computer
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu
from eo_tides.eo import tag_tides
from eo_tides.stats import tide_stats
from eo_tides.model import list_models
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
from matplotlib.colors import Normalize
import os
from datetime import datetime
import xarray as xr

# ====== CONFIGURATION ======
# Set the directory where tide model data is located
directory = "/media/thomas/Arctus_data2/0_Arctus_Project/Tidal_image/tide_model/"
# Confirm we have model data
list_models(directory=directory, show_supported=False)

# Study area and time period
bbox = [-79.33909156460851, 53.672762466089736, -78.82548072476476, 53.92905511251075]
start_date = "2023-06-01"
end_date = "2023-10-20"
# Extract year for file naming
year = start_date.split('-')[0]

satellite_sensors = ["sentinel-2-l2a"]
bands = ["green", "nir"]
tide_model = "FES2022"

# ====== DATA LOADING ======
# Connect to STAC catalog
catalog = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

# Configure cloud access
odc.stac.configure_rio(
    cloud_defaults=True,
    aws={"aws_unsigned": True},
)

# Query and load NDWI data without chunking
query = catalog.search(
    bbox=bbox,
    collections=satellite_sensors,
    datetime=f"{start_date}/{end_date}",
    query={"eo:cloud_cover": {"lt": 15}},
)

ds = odc.stac.load(
    items=query.item_collection(),
    bands=bands,
    crs="utm",
    resolution=10,
    groupby="solar_day",
    bbox=bbox,
    fail_on_error=False,
)

# ====== TIDE ANALYSIS ======
# Tag tides and calculate tide statistics
ds["tide_height"] = tag_tides(
    ds=ds,
    tidepost_lat=53.807734002743246,
    tidepost_lon=-79.06151187314309,
    model=tide_model,
    directory=directory,
)

tide_stats(
    ds=ds,
    tidepost_lat=53.807734002743246,
    tidepost_lon=-79.06151187314309,
    model=tide_model,
    directory=directory,
)

# Calculate NDWI
ds["ndwi"] = (ds.green - ds.nir) / (ds.green + ds.nir)
print(ds)

# Plot a single timestep
m1 = ds.ndwi.isel(time=10).odc.explore(vmin=-0.5, vmax=0.5, cmap="RdBu")
m1.save(f"map1_S2_{year}.html")

# ====== TIDE FILTERING ======
# Calculate low and high tide height thresholds
lowtide_cutoff = 0.20
hightide_cutoff = 0.80
lowtide_thresh, hightide_thresh = ds.tide_height.quantile([lowtide_cutoff, hightide_cutoff])
print(f"Low tide threshold: {lowtide_thresh:.2f} metres AMSL")
print(f"High tide threshold: {hightide_thresh:.2f} metres AMSL")

# Extract subset of low and high tide images
ds_lowtide = ds.sel(time=ds.tide_height <= lowtide_thresh)
ds_hightide = ds.sel(time=ds.tide_height >= hightide_thresh)

# Filter for seasons (April to November)
def is_amj(month):
    return (month >= 4) & (month <= 11)

ds_lowtideseasonal_data = ds_lowtide.sel(time=is_amj(ds_lowtide['time.month']))
ds_hightideseasonal_data = ds_hightide.sel(time=is_amj(ds_hightide['time.month']))

# Visualize tide distribution
plt.figure(figsize=(10, 6))
ds_hightideseasonal_data.tide_height.plot(marker="o", linewidth=0,
                                         label="High tide images \n 5% cloud cover \n April to November")
ds_lowtideseasonal_data.tide_height.plot(marker="o", linewidth=0,
                                        label="Low tide images \n 5% cloud cover \n April to November")
plt.axhline(lowtide_thresh, color="black", linestyle="dashed")
plt.axhline(hightide_thresh, color="black", linestyle="dashed")
plt.legend(bbox_to_anchor=(1.01, 0.6))
plt.title("Low and high tide satellite images", fontsize=14)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Tide Height (m)", fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig(f"tide_distribution_{year}.png", dpi=300, bbox_inches="tight")
plt.show()

# Save tide dates to CSV
pd.DataFrame({
    'time': ds_lowtideseasonal_data.time.values,
    'tide_height': ds_lowtideseasonal_data.tide_height.values
}).to_csv(f"lowtide_dates_{year}.csv", index=False)

pd.DataFrame({
    'time': ds_hightideseasonal_data.time.values,
    'tide_height': ds_hightideseasonal_data.tide_height.values
}).to_csv(f"hightide_dates_{year}.csv", index=False)

# ====== NDWI PROCESSING ======
# Calculate median NDWI values without chunking
print("Calculating median NDWI values...")
ndwi_lowtide_median = ds_lowtideseasonal_data.ndwi.median(dim="time")
ndwi_hightide_median = ds_hightideseasonal_data.ndwi.median(dim="time")
print("Median NDWI calculation complete")

# ====== THRESHOLD CALCULATION ======
# Otsu threshold calculation with NaN handling
def calculate_otsu_threshold(ndwi_data):
    valid_data = ndwi_data[np.isfinite(ndwi_data)]
    if len(valid_data) > 0:
        threshold = threshold_otsu(valid_data)
        return threshold
    return 0.0

# Calculate thresholds for low tide
print("Calculating Otsu thresholds...")
ndwi_lowtide_values = ndwi_lowtide_median.values
otsu_thresh_lowtide = calculate_otsu_threshold(ndwi_lowtide_values)
print(f"Low tide Otsu threshold: {otsu_thresh_lowtide:.4f}")

# Calculate thresholds for high tide
ndwi_hightide_values = ndwi_hightide_median.values
otsu_thresh_hightide = calculate_otsu_threshold(ndwi_hightide_values)
print(f"High tide Otsu threshold: {otsu_thresh_hightide:.4f}")

# ====== WATERLINE DETECTION ======
# Classify waterlines using Otsu's threshold
waterline_lowtide = ndwi_lowtide_median > otsu_thresh_lowtide
waterline_hightide = ndwi_hightide_median > otsu_thresh_hightide

# Generate HTML maps with enhanced styling
m_low = ndwi_lowtide_median.odc.explore(vmin=-0.5, vmax=0.5, cmap="RdBu",
                                       title=f"Low Tide NDWI ({year})")
m_low.save(f'lowtide_ndwi_{year}.html')

m_high = ndwi_hightide_median.odc.explore(vmin=-0.5, vmax=0.5, cmap="RdBu",
                                         title=f"High Tide NDWI ({year})")
m_high.save(f'hightide_ndwi_{year}.html')

# Plot waterline outputs with enhanced visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
waterline_lowtide.plot.imshow(ax=axes[0], cmap='Blues')
waterline_hightide.plot.imshow(ax=axes[1], cmap='Blues')
axes[0].set_title("Low tide waterline (Otsu threshold)", fontsize=14)
axes[1].set_title("High tide waterline (Otsu threshold)", fontsize=14)
for ax in axes:
    ax.grid(False)
    ax.set_xlabel("X Coordinate", fontsize=12)
    ax.set_ylabel("Y Coordinate", fontsize=12)
plt.tight_layout()
plt.savefig(f"waterlines_{year}.png", dpi=300, bbox_inches="tight")
plt.show()

# ====== INTERTIDAL ZONE CALCULATION ======
# Method 1: Using Otsu threshold
intertidal = ~waterline_lowtide & waterline_hightide
m3 = intertidal.odc.explore(title=f"Intertidal Zone - Otsu Method ({year})")
m3.save(f'intertidal_map_{year}.html')

# Method 2: Using fixed threshold (original approach)
ndwi_lowtide_bool = ndwi_lowtide_median > 0.0
ndwi_hightide_bool = ndwi_hightide_median > 0.0
intertidal_fixed_thresh = ~ndwi_lowtide_bool & ndwi_hightide_bool

# Create visualizations using fixed threshold method
m_fixed = intertidal_fixed_thresh.odc.explore(title=f"Intertidal Zone - Fixed Threshold ({year})")
m_fixed.save(f'intertidal_map_fixed_thresh_{year}.html')

# Plot comparison between Otsu and fixed threshold methods
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
intertidal.plot.imshow(ax=axes[0], cmap='Greens')
intertidal_fixed_thresh.plot.imshow(ax=axes[1], cmap='Greens')
axes[0].set_title("Intertidal zone (Otsu threshold)", fontsize=14)
axes[1].set_title("Intertidal zone (Fixed threshold = 0.0)", fontsize=14)
for ax in axes:
    ax.grid(False)
    ax.set_xlabel("X Coordinate", fontsize=12)
    ax.set_ylabel("Y Coordinate", fontsize=12)
plt.tight_layout()
plt.savefig(f"intertidal_comparison_{year}.png", dpi=300, bbox_inches="tight")
plt.show()

# ====== RASTER FILE EXPORT ======
# Function to save outputs as COGs
def save_as_cog(data, filename):
    print(f"Saving {filename}...")
    data.astype("float32").odc.write_cog(filename, overwrite=True)
    print(f"Saved {filename}")

# Save waterline maps as COGs
save_as_cog(waterline_lowtide, f"waterline_lowtide_map_{year}.tif")
save_as_cog(waterline_hightide, f"waterline_hightide_map_{year}.tif")
save_as_cog(intertidal, f"intertidal_map_{year}.tif")
save_as_cog(intertidal_fixed_thresh, f"intertidal_map_fixed_thresh_{year}.tif")

# ====== SHAPEFILE CONVERSION ======
# Function to convert waterline raster to shapefile
def raster_to_shapefile(raster, output_path):
    print(f"Converting {raster} to shapefile...")
    try:
        with rasterio.open(raster) as src:
            image = src.read(1)  # Read the first band
            transform = src.transform

            # Generate shapes from the raster
            shapes_generator = shapes(image, transform=transform)
            geometries = [
                {"geometry": shape(geom), "properties": {"value": value}}
                for geom, value in shapes_generator if value == 1  # Filter for waterline
            ]

        # Create GeoDataFrame
        gdf = gpd.GeoDataFrame.from_features(geometries, crs=src.crs)
        gdf.to_file(output_path, driver="ESRI Shapefile")
        print(f"Shapefile exported to {output_path}")
    except Exception as e:
        print(f"Error converting {raster} to shapefile: {str(e)}")

# Export waterlines as shapefiles
raster_to_shapefile(f"waterline_lowtide_map_{year}.tif", f"waterline_lowtide_{year}.shp")
raster_to_shapefile(f"waterline_hightide_map_{year}.tif", f"waterline_hightide_{year}.shp")
raster_to_shapefile(f"intertidal_map_{year}.tif", f"intertidal_zone_{year}.shp")
raster_to_shapefile(f"intertidal_map_fixed_thresh_{year}.tif", f"intertidal_zone_fixed_thresh_{year}.shp")

# ====== RGB VISUALIZATION ======
# Load RGB bands for visualization
rgb_query = catalog.search(
    bbox=bbox,
    collections=satellite_sensors,
    datetime=f"{start_date}/{end_date}",
    query={"eo:cloud_cover": {"lt": 15}},
)

# Load RGB data without chunking
print("Loading RGB data...")
ds_rgb = odc.stac.load(
    items=rgb_query.item_collection(),
    bands=["red", "green", "blue"],
    crs="utm",
    resolution=20,
    groupby="solar_day",
    bbox=bbox,
    fail_on_error=False,
)
print("RGB data loaded")

# Enhanced RGB visualization function
def visualize_rgb(dataset, time_val, title, filename_base):
    try:
        print(f"Creating RGB visualization for {time_val}...")
        # Find matching RGB image
        matching_rgb = ds_rgb.sel(time=time_val, method="nearest")
        rgb = matching_rgb[["red", "green", "blue"]].to_array()
        # Normalize RGB values with robust scaling
        rgb_min = np.nanpercentile(rgb.values, 2)  # 2nd percentile for better contrast
        rgb_max = np.nanpercentile(rgb.values, 98)  # 98th percentile
        rgb_norm = np.clip((rgb - rgb_min) / (rgb_max - rgb_min), 0, 1)
        # Save as TIF with year in filename
        rgb_xr = xr.DataArray(rgb_norm, dims=rgb.dims, coords=rgb.coords)
        rgb_xr.odc.write_cog(f"{filename_base}_{year}.tif", overwrite=True)
        # Create enhanced RGB visualization
        plt.figure(figsize=(12, 12))
        plt.imshow(
            np.transpose(rgb_norm.values, axes=(1, 2, 0)),
            interpolation='nearest'
        )
        plt.title(f"{title} ({time_val})", fontsize=16)
        plt.xlabel("X Coordinate", fontsize=12)
        plt.ylabel("Y Coordinate", fontsize=12)
        plt.grid(False)
        plt.savefig(f"{filename_base}_{year}.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved RGB visualization: {filename_base}_{year}.png")
        return True
    except Exception as e:
        print(f"Error creating RGB visualization: {str(e)}")
        return False

# Export RGB images for low tide and high tide conditions
if len(ds_lowtideseasonal_data.time) > 0:
    # Get the time of lowest tide image
    low_tide_idx = ds_lowtideseasonal_data.tide_height.argmin().item()
    low_tide_time = ds_lowtideseasonal_data.time[low_tide_idx].values
    visualize_rgb(ds_rgb, low_tide_time, "Low Tide RGB Image", "lowtide_rgb")

if len(ds_hightideseasonal_data.time) > 0:
    # Get the time of highest tide image
    high_tide_idx = ds_hightideseasonal_data.tide_height.argmax().item()
    high_tide_time = ds_hightideseasonal_data.time[high_tide_idx].values
    visualize_rgb(ds_rgb, high_tide_time, "High Tide RGB Image", "hightide_rgb")

print(f"Processing complete for {year}.")