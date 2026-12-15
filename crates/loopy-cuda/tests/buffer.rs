#![cfg(feature = "cuda")]

use loopy_cuda::{CudaDevice, CudaStream, GraphCapture, PinnedHostBuffer};

#[test]
fn pinned_storage_starts_initialized_and_validates_the_entire_range() {
    for len in [0, 1, 4, 15, 16] {
        let mut pinned = PinnedHostBuffer::alloc(len).unwrap();
        assert_eq!(pinned.len(), len);
        assert_eq!(pinned.is_empty(), len == 0);
        assert_eq!(pinned.as_slice(), vec![0; len]);
        assert!(pinned.write_pod(&vec![0u8; len + 1]).is_err());
        assert!(pinned.read_pod_vec::<u8>(len + 1).is_err());
    }
    let mut pinned = PinnedHostBuffer::alloc(17).unwrap();
    assert!(pinned.as_slice().iter().all(|&b| b == 0));
    assert_eq!(pinned.write_pod(&[1u64, 2]).unwrap(), 16);
    assert_eq!(pinned.read_pod_vec::<u64>(2).unwrap(), [1, 2]);
    assert!(pinned.read_pod_vec::<u64>(usize::MAX).is_err());
    assert!(pinned.read_pod::<[u8; 18]>().is_err());
    assert!(pinned.write_pod(&[1u32; 5]).is_err());
    assert!(PinnedHostBuffer::alloc(usize::MAX).is_err());
}

#[test]
fn logical_bounds_exclude_device_alignment_padding() {
    let dev = CudaDevice::system_default().unwrap();
    let stream = dev.default_stream();
    let buf = dev.alloc_zeroed(5, None).unwrap();
    assert!(buf.view(4, 2).is_err());
    assert!(buf.view(0, 5).unwrap().slice(1, usize::MAX).is_err());
    assert!(buf.upload_async(stream, &[0; 6]).is_err());
    assert!(dev.ensure_staging_upload(&buf, &[0; 6]).is_err());
    assert!(buf.read_u32(stream, usize::MAX).is_err());
    assert!(buf.read_f32(stream, 2).is_err());
    assert!(dev.alloc_uninit(usize::MAX, None).is_err());
    dev.ensure_staging_upload(&buf, &[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(buf.read_pod::<[u8; 5]>(stream).unwrap(), [1, 2, 3, 4, 5]);
}

#[test]
fn async_copies_protect_host_storage_until_completion() {
    let dev = CudaDevice::system_default().unwrap();
    let buf = dev.alloc_uninit(4, None).unwrap();
    let mut pinned = PinnedHostBuffer::alloc(4).unwrap();
    let other = CudaStream::new().unwrap();
    let mut data = [123u32];
    buf.upload_pod_async(&other, &data).unwrap();
    data[0] = 456;
    buf.download_to_pinned_async(&other, &mut pinned, 4).unwrap();
    drop(other);
    assert_eq!(pinned.read_pod::<u32>().unwrap(), 123);

    let stream = dev.default_stream();
    pinned.write_pod(&data).unwrap();
    buf.upload_from_pinned_async(stream, &pinned, 4).unwrap();
    pinned.as_mut_slice().fill(0);
    assert_eq!(buf.read_pod::<u32>(stream).unwrap(), 456);

    let second = CudaStream::new().unwrap();
    let dst = dev.alloc_uninit(4, None).unwrap();
    buf.download_to_pinned_async(stream, &mut pinned, 4).unwrap();
    dst.upload_from_pinned_async(&second, &pinned, 4).unwrap();
    drop(pinned);
    assert_eq!(dst.read_pod::<u32>(&second).unwrap(), 456);
}

#[test]
fn captured_graph_cannot_replay_borrowed_host_addresses() {
    let dev = CudaDevice::system_default().unwrap();
    let stream = dev.default_stream();
    let buf = dev.alloc_uninit(4, None).unwrap();
    let mut pinned = PinnedHostBuffer::alloc(4).unwrap();
    GraphCapture::begin(stream).unwrap();
    let upload = buf.upload_from_pinned_async(stream, &pinned, 4);
    let download = buf.download_to_pinned_async(stream, &mut pinned, 4);
    GraphCapture::end_raw(stream).unwrap();
    assert!(upload.is_err());
    assert!(download.is_err());
}
