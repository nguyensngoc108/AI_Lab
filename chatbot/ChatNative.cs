using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class AiLabChatNative
{
    [StructLayout(LayoutKind.Sequential)]
    private struct MemoryStatus
    {
        public uint Length, Load;
        public ulong TotalPhysical, AvailablePhysical, TotalPageFile, AvailablePageFile;
        public ulong TotalVirtual, AvailableVirtual, AvailableExtendedVirtual;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct ProcessEntry
    {
        public uint Size, Usage, Pid;
        public UIntPtr DefaultHeap;
        public uint Module, Threads, ParentPid;
        public int Priority;
        public uint Flags;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 260)]
        public string Exe;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatus status);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr CreateToolhelp32Snapshot(uint flags, uint pid);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool Process32FirstW(IntPtr snapshot, ref ProcessEntry entry);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool Process32NextW(IntPtr snapshot, ref ProcessEntry entry);
    [DllImport("kernel32.dll")]
    private static extern bool CloseHandle(IntPtr handle);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool K32EmptyWorkingSet(IntPtr process);
    [DllImport("iphlpapi.dll")]
    private static extern uint GetExtendedTcpTable(IntPtr table, ref int length, bool sort,
        int ipVersion, int tableClass, int reserved);

    public static int LoopbackListenerPid(int port)
    {
        const int ipv4 = 2, ownerPidListeners = 3, insufficientBuffer = 122;
        const int headerSize = 4, rowSize = 24;
        int length = 0;
        uint result = GetExtendedTcpTable(IntPtr.Zero, ref length, false, ipv4, ownerPidListeners, 0);
        for (int attempt = 0; result == insufficientBuffer && attempt < 3; attempt++)
        {
            IntPtr buffer = Marshal.AllocHGlobal(length);
            try
            {
                result = GetExtendedTcpTable(buffer, ref length, false, ipv4, ownerPidListeners, 0);
                if (result != 0) continue;
                int rows = Marshal.ReadInt32(buffer);
                for (int index = 0; index < rows; index++)
                {
                    int row = headerSize + index * rowSize;
                    int address = Marshal.ReadInt32(buffer, row + 4);
                    int rawPort = Marshal.ReadInt32(buffer, row + 8) & 0xffff;
                    int localPort = ((rawPort & 0xff) << 8) | (rawPort >> 8);
                    if (address == 0x0100007f && localPort == port)
                        return Marshal.ReadInt32(buffer, row + 20);
                }
                return 0;
            }
            finally { Marshal.FreeHGlobal(buffer); }
        }
        throw new Win32Exception((int)result);
    }

    public static long AvailableMiB()
    {
        var status = new MemoryStatus { Length = (uint)Marshal.SizeOf(typeof(MemoryStatus)) };
        if (!GlobalMemoryStatusEx(ref status)) throw new Win32Exception();
        return (long)(status.AvailablePhysical / 1048576);
    }

    public static int[] Descendants(int root)
    {
        const uint processSnapshot = 2;
        IntPtr snapshot = CreateToolhelp32Snapshot(processSnapshot, 0);
        if (snapshot == new IntPtr(-1)) throw new Win32Exception();
        var parents = new Dictionary<uint, uint>();
        try
        {
            var entry = new ProcessEntry { Size = (uint)Marshal.SizeOf(typeof(ProcessEntry)) };
            if (!Process32FirstW(snapshot, ref entry)) throw new Win32Exception();
            do { parents[entry.Pid] = entry.ParentPid; }
            while (Process32NextW(snapshot, ref entry));
            const int noMoreFiles = 18;
            int error = Marshal.GetLastWin32Error();
            if (error != noMoreFiles) throw new Win32Exception(error);
        }
        finally { CloseHandle(snapshot); }

        var family = new HashSet<uint> { (uint)root };
        int previousCount;
        do
        {
            previousCount = family.Count;
            foreach (var item in parents)
                if (family.Contains(item.Value)) family.Add(item.Key);
        }
        while (family.Count != previousCount);
        family.Remove((uint)root);
        return new List<uint>(family).ConvertAll(id => (int)id).ToArray();
    }

    public static void TrimWorkingSet(IntPtr process)
    {
        if (!K32EmptyWorkingSet(process)) throw new Win32Exception();
    }
}
