/**
 * Tiện ích kiểm tra quyền thiết bị (Camera / Micro).
 *
 * Nguyên nhân phổ biến nhất của lỗi "Permission denied" / `NotAllowedError`:
 * trang được mở bằng **HTTP trên IP LAN** (ví dụ `http://10.0.140.27:5173/`).
 * Theo đặc tả Secure Context của W3C, `navigator.mediaDevices` chỉ được
 * expose trong secure context (`https://` hoặc `localhost` / `127.0.0.1`).
 * Khi đó `navigator.mediaDevices` là `undefined` và trình duyệt báo
 * "Permission denied" dù người dùng đã cấp quyền trong cài đặt hệ thống.
 */

/** `true` khi trang chạy trong secure context (https hoặc localhost). */
export function laSecureContext(): boolean {
  if (typeof window === 'undefined') return false;
  if (typeof window.isSecureContext === 'boolean') return window.isSecureContext;
  // Fallback cho trình duyệt cũ không hỗ trợ `isSecureContext`
  return (
    window.location.protocol === 'https:' ||
    window.location.hostname === 'localhost' ||
    window.location.hostname === '127.0.0.1' ||
    window.location.hostname === '::1'
  );
}

/** `true` khi đang truy cập qua IP LAN (không phải localhost). */
export function laIpLan(): boolean {
  if (typeof window === 'undefined') return false;
  const host = window.location.hostname;
  return host !== 'localhost' && host !== '127.0.0.1' && host !== '::1' && host !== '';
}

/** Kiểm tra `getUserMedia` có khả dụng không. */
export function coGetUserMedia(): boolean {
  return typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia;
}

/**
 * Sinh thông báo lỗi thân thiện khi không mở được Camera/Micro.
 *
 * @param tenThietBi 'Camera' | 'Micro'
 * @param loiGoc       lỗi gốc từ `getUserMedia` (nếu có)
 */
export function thongDiepLoiThietBi(tenThietBi: 'Camera' | 'Micro', loiGoc?: unknown): string {
  const ten = tenThietBi === 'Camera' ? 'Camera' : 'Micro';

  // 1. Không có `mediaDevices` -> chắc chắn là insecure context (HTTP + IP LAN)
  if (!coGetUserMedia()) {
    if (laIpLan()) {
      return (
        `Không thể mở ${ten}: trang đang mở bằng HTTP trên IP mạng nội bộ (${window.location.hostname}). ` +
        `Trình duyệt chỉ cấp quyền ${ten.toLowerCase()} cho trang bảo mật (HTTPS) hoặc "localhost".\n` +
        `Cách khắc phục:\n` +
        `  • Trên máy này: mở http://localhost:5173/ thay vì http://${window.location.hostname}:5173/\n` +
        `  • Trên điện thoại/iPad (hoặc máy khác): chạy "npm run dev:https" rồi vào https://${window.location.hostname}:5173/`
      );
    }
    return (
      `Không thể mở ${ten}: trình duyệt này không hỗ trợ WebRTC ${ten.toLowerCase()}. ` +
      `Hãy thử trình duyệt khác (Chrome, Edge) hoặc cập nhật lên phiên bản mới hơn.`
    );
  }

  // 2. Có `mediaDevices` nhưng vẫn lỗi -> lỗi quyền thật (đã chặn trong cài đặt hệ thống / trình duyệt)
  const tenLoi = loiGoc instanceof Error ? loiGoc.name : '';
  const thongDiepGoc = loiGoc instanceof Error ? loiGoc.message : String(loiGoc ?? '');

  if (tenLoi === 'NotAllowedError' || tenLoi === 'SecurityError') {
    return (
      `Không thể mở ${ten}: quyền bị từ chối (${thongDiepGoc || tenLoi}).\n` +
      `Cách khắc phục:\n` +
      `  • Bấm biểu tượng camera/micro trên thanh địa chỉ → chọn "Cho phép"\n` +
      `  • Mở cài đặt quyền của trình duyệt cho trang này và bật ${ten}\n` +
      `  • Đảm bảo không có ứng dụng khác đang dùng ${ten.toLowerCase()}`
    );
  }

  if (tenLoi === 'NotFoundError' || tenLoi === 'OverconstrainedError') {
    return (
      `Không thể mở ${ten}: không tìm thấy thiết bị phù hợp hoặc thiết bị đang bị ứng dụng khác chiếm. ` +
      `Thử tắt ứng dụng đang dùng camera rồi bấm lại.`
    );
  }

  return `Không thể mở ${ten}: ${thongDiepGoc || 'lỗi không xác định'}`;
}
