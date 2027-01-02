// ocr_worker.cs — Persistent zero-bloat Windows native WinRT OCR worker (<100ms/frame).
// Uses direct Win32 BitBlt into a reusable 32-bit DIB section (zero GC churn, ~15ms capture)
// + Windows.Media.Ocr with BitmapAlphaMode.Ignore (so alpha=0 DWM/DirectComposition windows read cleanly).

using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;
using Windows.Security.Cryptography;
using Windows.Storage.Streams;

class OcrWorker
{
    const int SRCCOPY = 0x00CC0020;
    const int BI_RGB = 0;
    const int DIB_RGB_COLORS = 0;
    const int HALFTONE = 4;

    [StructLayout(LayoutKind.Sequential)]
    struct BITMAPINFOHEADER
    {
        public uint biSize;
        public int biWidth;
        public int biHeight;
        public ushort biPlanes;
        public ushort biBitCount;
        public uint biCompression;
        public uint biSizeImage;
        public int biXPelsPerMeter;
        public int biYPelsPerMeter;
        public uint biClrUsed;
        public uint biClrImportant;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct BITMAPINFO
    {
        public BITMAPINFOHEADER bmiHeader;
    }

    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr value);
    [DllImport("user32.dll")] static extern int GetSystemMetrics(int nIndex);
    [DllImport("user32.dll")] static extern IntPtr GetDC(IntPtr hWnd);
    [DllImport("user32.dll")] static extern int ReleaseDC(IntPtr hWnd, IntPtr hDC);
    [DllImport("gdi32.dll")] static extern IntPtr CreateCompatibleDC(IntPtr hdc);
    [DllImport("gdi32.dll")] static extern bool DeleteDC(IntPtr hdc);
    [DllImport("gdi32.dll")] static extern IntPtr CreateDIBSection(IntPtr hdc, ref BITMAPINFO pbmi, uint iUsage, out IntPtr ppvBits, IntPtr hSection, uint dwOffset);
    [DllImport("gdi32.dll")] static extern IntPtr SelectObject(IntPtr hdc, IntPtr hgdiobj);
    [DllImport("gdi32.dll")] static extern bool DeleteObject(IntPtr hObject);
    [DllImport("gdi32.dll")] static extern bool BitBlt(IntPtr hdcDest, int xDest, int yDest, int w, int h, IntPtr hdcSrc, int xSrc, int ySrc, int rop);
    [DllImport("gdi32.dll")] static extern bool StretchBlt(IntPtr hdcDest, int xDest, int yDest, int wDest, int hDest, IntPtr hdcSrc, int xSrc, int ySrc, int wSrc, int hSrc, int rop);
    [DllImport("gdi32.dll")] static extern int SetStretchBltMode(IntPtr hdc, int mode);

    // Reusable DIB capture cache to eliminate per-frame allocations
    static IntPtr s_memDc = IntPtr.Zero;
    static IntPtr s_dib = IntPtr.Zero;
    static IntPtr s_bits = IntPtr.Zero;
    static int s_tw = 0, s_th = 0;
    static byte[] s_buf = null;

    static void EnsureDib(IntPtr scrDc, int tw, int th)
    {
        if (s_memDc == IntPtr.Zero)
            s_memDc = CreateCompatibleDC(scrDc);
        if (s_tw == tw && s_th == th && s_dib != IntPtr.Zero)
            return;

        if (s_dib != IntPtr.Zero) { DeleteObject(s_dib); s_dib = IntPtr.Zero; }

        var bmi = new BITMAPINFO();
        bmi.bmiHeader.biSize = (uint)Marshal.SizeOf(typeof(BITMAPINFOHEADER));
        bmi.bmiHeader.biWidth = tw;
        bmi.bmiHeader.biHeight = -th; // top-down BGRA
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB;

        s_dib = CreateDIBSection(scrDc, ref bmi, DIB_RGB_COLORS, out s_bits, IntPtr.Zero, 0);
        SelectObject(s_memDc, s_dib);
        s_tw = tw;
        s_th = th;
        s_buf = new byte[tw * th * 4];
    }

    static string EscapeJson(string s)
    {
        if (string.IsNullOrEmpty(s)) return "\"\"";
        var sb = new StringBuilder(s.Length + 8);
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"': sb.Append("\\\""); break;
                case '\\': sb.Append("\\\\"); break;
                case '\n': sb.Append("\\n"); break;
                case '\r': sb.Append("\\r"); break;
                case '\t': sb.Append("\\t"); break;
                default:
                    if (c < 0x20) sb.AppendFormat("\\u{0:x4}", (int)c);
                    else sb.Append(c);
                    break;
            }
        }
        sb.Append('"');
        return sb.ToString();
    }

    static OcrResult RunOcrRegion(OcrEngine engine, int x, int y, int w, int h, out long capMs, out long ocrMs, out double invScale)
    {
        var sw = Stopwatch.StartNew();
        int tw = w;
        int th = h;
        invScale = 1.0;
        if (w > 1440)
        {
            double scale = 1440.0 / w;
            tw = 1440;
            th = Math.Max(32, (int)Math.Round(h * scale));
            invScale = (double)w / tw;
        }

        IntPtr scrDc = GetDC(IntPtr.Zero);
        try
        {
            EnsureDib(scrDc, tw, th);
            if (tw == w && th == h)
            {
                BitBlt(s_memDc, 0, 0, tw, th, scrDc, x, y, SRCCOPY);
            }
            else
            {
                SetStretchBltMode(s_memDc, HALFTONE);
                StretchBlt(s_memDc, 0, 0, tw, th, scrDc, x, y, w, h, SRCCOPY);
            }
            Marshal.Copy(s_bits, s_buf, 0, s_buf.Length);
        }
        finally
        {
            ReleaseDC(IntPtr.Zero, scrDc);
        }
        capMs = sw.ElapsedMilliseconds;
        sw.Restart();

        IBuffer buf = CryptographicBuffer.CreateFromByteArray(s_buf);
        // CRITICAL: BitmapAlphaMode.Ignore so DWM / DirectComposition alpha=0 pixels remain fully visible!
        using (var sbmp = SoftwareBitmap.CreateCopyFromBuffer(buf, BitmapPixelFormat.Bgra8, tw, th, BitmapAlphaMode.Ignore))
        {
            var res = engine.RecognizeAsync(sbmp).AsTask().GetAwaiter().GetResult();
            ocrMs = sw.ElapsedMilliseconds;
            return res;
        }
    }

    static int Main(string[] args)
    {
        Console.InputEncoding = Encoding.UTF8;
        Console.OutputEncoding = Encoding.UTF8;
        try { SetProcessDpiAwarenessContext(new IntPtr(-4)); } catch { }

        OcrEngine engine = OcrEngine.TryCreateFromUserProfileLanguages();
        if (engine == null)
        {
            var langs = OcrEngine.AvailableRecognizerLanguages;
            if (langs != null && langs.Count > 0)
                engine = OcrEngine.TryCreateFromLanguage(langs[0]);
        }
        if (engine == null)
        {
            Console.WriteLine("{\"ready\":false,\"error\":\"No Windows OCR language pack available\"}");
            Console.Out.Flush();
            return 1;
        }

        Console.WriteLine("{\"ready\":true,\"lang\":" + EscapeJson(engine.RecognizerLanguage.LanguageTag) + "}");
        Console.Out.Flush();

        string line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (line.Length == 0) continue;
            if (line == "QUIT" || line == "EXIT") break;

            try
            {
                int sw = Math.Max(1, GetSystemMetrics(0));
                int sh = Math.Max(1, GetSystemMetrics(1));
                int rx = 0, ry = 0, rw = sw, rh = sh;

                var parts = line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length >= 5 && parts[0] == "RECT")
                {
                    rx = Math.Max(0, Math.Min(sw - 16, int.Parse(parts[1])));
                    ry = Math.Max(0, Math.Min(sh - 16, int.Parse(parts[2])));
                    rw = Math.Max(16, Math.Min(sw - rx, int.Parse(parts[3])));
                    rh = Math.Max(16, Math.Min(sh - ry, int.Parse(parts[4])));
                }

                long capMs, ocrMs;
                double invScale;
                OcrResult res = RunOcrRegion(engine, rx, ry, rw, rh, out capMs, out ocrMs, out invScale);

                var sb = new StringBuilder(4096);
                sb.Append("{\"ok\":true,\"cap_ms\":");
                sb.Append(capMs);
                sb.Append(",\"ocr_ms\":");
                sb.Append(ocrMs);
                sb.Append(",\"ms\":");
                sb.Append(capMs + ocrMs);
                sb.Append(",\"lines\":[");
                bool first = true;
                int emitted = 0;
                if (res != null && res.Lines != null)
                {
                    foreach (var oline in res.Lines)
                    {
                        if (emitted >= 80) break;
                        string txt = (oline.Text ?? "").Trim();
                        if (txt.Length == 0) continue;
                        if (txt.Length > 72) txt = txt.Substring(0, 72);

                        double minX = double.MaxValue, minY = double.MaxValue;
                        double maxX = 0, maxY = 0;
                        foreach (var wd in oline.Words)
                        {
                            var b = wd.BoundingRect;
                            if (b.X < minX) minX = b.X;
                            if (b.Y < minY) minY = b.Y;
                            if (b.X + b.Width > maxX) maxX = b.X + b.Width;
                            if (b.Y + b.Height > maxY) maxY = b.Y + b.Height;
                        }
                        if (maxX <= minX || maxY <= minY) continue;
                        int cx = rx + (int)Math.Round(((minX + maxX) * 0.5) * invScale);
                        int cy = ry + (int)Math.Round(((minY + maxY) * 0.5) * invScale);
                        int bw = Math.Max(4, (int)Math.Round((maxX - minX) * invScale));
                        int bh = Math.Max(4, (int)Math.Round((maxY - minY) * invScale));

                        if (!first) sb.Append(',');
                        first = false;
                        sb.Append('[');
                        sb.Append(EscapeJson(txt));
                        sb.Append(',');
                        sb.Append(cx);
                        sb.Append(',');
                        sb.Append(cy);
                        sb.Append(',');
                        sb.Append(bw);
                        sb.Append(',');
                        sb.Append(bh);
                        sb.Append(']');
                        emitted++;
                    }
                }
                sb.Append("]}");
                Console.WriteLine(sb.ToString());
                Console.Out.Flush();
            }
            catch (Exception ex)
            {
                Console.WriteLine("{\"ok\":false,\"error\":" + EscapeJson(ex.Message) + ",\"lines\":[]}");
                Console.Out.Flush();
            }
        }
        if (s_dib != IntPtr.Zero) DeleteObject(s_dib);
        if (s_memDc != IntPtr.Zero) DeleteDC(s_memDc);
        return 0;
    }
}
