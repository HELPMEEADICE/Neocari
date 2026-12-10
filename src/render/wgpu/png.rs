use std::{
    error::Error,
    fs::File,
    io::{BufReader, Seek},
    path::{Path, PathBuf},
};

use super::{WgpuLive2dRenderer, WgpuTexture, WgpuTextureError};
use crate::assets::DecodedTexture;

/// An image could not be decoded or uploaded as a model texture.
#[derive(Debug, thiserror::Error)]
#[error("failed to load texture {path}: {source}")]
pub struct WgpuTextureLoadError {
    path: PathBuf,
    #[source]
    source: Box<dyn Error + Send + Sync>,
}

impl WgpuLive2dRenderer {
    /// Decodes and uploads a PNG as RGBA8, matching the regular asset loader.
    /// Ordinary 8-bit atlases stream through scanline storage into the GPU
    /// transfer buffer.
    pub fn load_png_texture(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: impl AsRef<Path>,
    ) -> Result<WgpuTexture, WgpuTextureLoadError> {
        let path = path.as_ref();
        self.upload_png(device, queue, path, |_, _, _| {})
            .map_err(|source| WgpuTextureLoadError {
                path: path.to_owned(),
                source,
            })
    }

    /// Uploads a model texture and visits its tightly packed RGBA8 rows in file
    /// order. Non-interlaced 8-bit PNGs can stream through a transfer buffer.
    /// Other files use the regular image decoder's conversions. A streaming
    /// decode error may occur after some rows have already been visited.
    pub fn load_texture_with_rows(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: impl AsRef<Path>,
        visit_row: impl FnMut(u32, u32, &[u8]),
    ) -> Result<WgpuTexture, WgpuTextureLoadError> {
        let path = path.as_ref();
        let result = if image::ImageFormat::from_path(path).ok() == Some(image::ImageFormat::Png) {
            self.upload_png(device, queue, path, visit_row)
        } else {
            DecodedTexture::load(path)
                .map_err(|error| Box::new(error) as Box<dyn Error + Send + Sync>)
                .and_then(|pixels| {
                    self.upload_decoded(
                        device,
                        queue,
                        (pixels.width(), pixels.height()),
                        pixels.rgba(),
                        visit_row,
                    )
                })
        };
        result.map_err(|source| WgpuTextureLoadError {
            path: path.to_owned(),
            source,
        })
    }

    fn upload_png(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
        mut visit_row: impl FnMut(u32, u32, &[u8]),
    ) -> Result<WgpuTexture, Box<dyn Error + Send + Sync>> {
        let mut file = BufReader::new(File::open(path)?);
        let mut limits = image::Limits::default();
        let max_bytes = usize::try_from(limits.max_alloc.unwrap_or(u64::MAX)).unwrap_or(usize::MAX);
        let mut decoder =
            png::Decoder::new_with_limits(&mut file, png::Limits { bytes: max_bytes });
        decoder.set_transformations(png::Transformations::EXPAND);
        let mut reader = decoder.read_info()?;
        let info = reader.info();
        let (width, height) = (info.width, info.height);
        limits.check_dimensions(width, height)?;
        let device_limits = device.limits();
        if width > device_limits.max_texture_dimension_2d
            || height > device_limits.max_texture_dimension_2d
        {
            return Err(WgpuTextureError::InvalidTextureSize { width, height }.into());
        }
        let row_bytes = width * 4;
        let stride = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let transfer_size = u64::from(stride) * u64::from(height);

        let (color, depth) = reader.output_color_type();
        if depth != png::BitDepth::Eight
            || color == png::ColorType::Indexed
            || info.interlaced
            || info.animation_control.is_some()
            || transfer_size > device_limits.max_buffer_size
            || usize::try_from(transfer_size).is_err()
        {
            // Keep the image decoder's color conversions and Adam7/APNG handling.
            drop(reader);
            file.rewind()?;
            let pixels = image::ImageReader::with_format(file, image::ImageFormat::Png)
                .decode()?
                .into_rgba8();
            return self.upload_decoded(device, queue, (width, height), &pixels, visit_row);
        }

        limits.reserve(u64::from(width) * u64::from(height) * color.samples() as u64)?;
        let transfer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("live2d.png.upload"),
            size: transfer_size,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        {
            let mut mapped = transfer.slice(..).get_mapped_range_mut()?;
            let mut converted = Vec::new();
            if color != png::ColorType::Rgba {
                converted.resize(row_bytes as usize, 0);
            }
            let mut offset = 0;
            while let Some(row) = reader.next_row()? {
                let pixels = if converted.is_empty() {
                    row.data()
                } else {
                    expand_rgba_row(color, row.data(), &mut converted);
                    &converted
                };
                visit_row(width, height, pixels);
                mapped
                    .slice(offset..offset + row_bytes as usize)
                    .copy_from_slice(pixels);
                offset += stride as usize;
            }
        }
        transfer.unmap();
        let texture = self.allocate_rgba8_texture(device, width, height);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("live2d.png.upload"),
        });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &transfer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: Some(height),
                },
            },
            texture.texture.as_image_copy(),
            texture.texture.size(),
        );
        queue.submit([encoder.finish()]);
        Ok(texture)
    }

    fn upload_decoded(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        (width, height): (u32, u32),
        pixels: &[u8],
        mut visit_row: impl FnMut(u32, u32, &[u8]),
    ) -> Result<WgpuTexture, Box<dyn Error + Send + Sync>> {
        let texture = self.create_rgba8_texture(device, queue, width, height, pixels)?;
        queue.submit([]);
        for row in pixels.chunks_exact(width as usize * 4) {
            visit_row(width, height, row);
        }
        Ok(texture)
    }
}

fn expand_rgba_row(color: png::ColorType, source: &[u8], output: &mut [u8]) {
    let (pixels, _) = output.as_chunks_mut::<4>();
    match color {
        png::ColorType::Rgb => {
            for (rgba, rgb) in pixels.iter_mut().zip(source.as_chunks::<3>().0) {
                rgba.copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
        png::ColorType::Grayscale => {
            for (rgba, &gray) in pixels.iter_mut().zip(source) {
                rgba.copy_from_slice(&[gray, gray, gray, 255]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for (rgba, gray_alpha) in pixels.iter_mut().zip(source.as_chunks::<2>().0) {
                let gray = gray_alpha[0];
                rgba.copy_from_slice(&[gray, gray, gray, gray_alpha[1]]);
            }
        }
        png::ColorType::Rgba | png::ColorType::Indexed => unreachable!(),
    }
}
