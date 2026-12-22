/* Minimal static PIE x86_64 Linux ELF linker script for frn0.
 *
 * Produces a position-independent static executable (ET_DYN with zero PT_INTERP
 * and zero DT_NEEDED) supporting full Linux kernel ASLR, exact AT_PHDR, and strict W^X:
 *   - Segment 0 (R E): ELF headers (FILEHDR PHDRS), .text, .rodata, relocation tables
 *   - Segment 1 (R W): .data.rel.ro, .dynamic, .got (sealed by _start), then mutable .bss
 *   - GNU_STACK (R W): non-executable stack
 */
ENTRY(_start)

PHDRS
{
    text PT_LOAD FILEHDR PHDRS FLAGS(5); /* PF_R | PF_X, p_offset=0 / p_vaddr=0 for exact AT_PHDR */
    data PT_LOAD FLAGS(6);               /* PF_R | PF_W */
    dynamic PT_DYNAMIC FLAGS(6);         /* DF_1_PIE + DT_RELA metadata (zero DT_NEEDED, zero PT_INTERP) */
    stack PT_GNU_STACK FLAGS(6);         /* PF_R | PF_W (non-executable stack) */
}

SECTIONS
{
    PROVIDE_HIDDEN(__ehdr_start = 0);
    . = 0 + SIZEOF_HEADERS;

    /* Keep cold code from shifting the inner loops across 64-byte boundaries. */
    .text : {
        *(.text._start)
        *(.text.*scan_ascii)
        *(.text.*sort_entry_slice)
        *(.text.*find_line_end)
        *(.text.*line_start_col)
        *(.text.*decode_utf8)
        *(.text.*is_valid_utf8_no_nul)
        *(.text.*contains_delta)
        /* Keep the newline scan loop in one 64-byte line in both profiles. */
        *(.text.*count_newlines_sse2)
        *(.text.*selected_entry_idx)
        /* Keep first-walk and per-name filtering independent of frame code size. */
        *(.text.*filter_visible)
        *(.text.*ensure_full_walk)
        *(.text.*other_char_display_width)
        *(.text.OUTLINED_FUNCTION_*)
        *(.text.memcpy)
        *(.text.*19decode_display_unit)
        *(.text.*11line_prefix)
        *(.text.*9RangeFromj*10SliceIndexShE5index*)
        *(.text.*12display_unit) *(.text.*9line_unit)
        *(.text SORT_BY_ALIGNMENT(.text.*))
    } :text

    .rodata : ALIGN(16) {
        *(.rodata SORT_BY_ALIGNMENT(.rodata.*))
    } :text

    /* Fit the byte-aligned string table before the next 8-byte boundary. */
    .dynstr : {
        *(.dynstr)
    } :text

    .rela.dyn : ALIGN(8) {
        PROVIDE_HIDDEN(__rela_dyn_start = .);
        *(.rela.dyn .rela.*)
        PROVIDE_HIDDEN(__rela_dyn_end = .);
    } :text

    .dynsym : ALIGN(8) {
        *(.dynsym)
    } :text

    .hash : ALIGN(4) {
        *(.hash)
    } :text

    .gnu.hash : ALIGN(8) {
        *(.gnu.hash)
    } :text

    /* Advance virtual address by one page while preserving (vaddr % 0x1000 == off % 0x1000)
     * so RX and RW segments live on distinct pages (strict W^X) without wasting file padding.
     * Align to 16 first so __rw_start matches PT_LOAD[1].p_vaddr identically on lld and GNU ld.
     */
    . = ALIGN(16);
    . = . + 0x1000;
    PROVIDE_HIDDEN(__rw_start = .);
    HIDDEN(__relro_start = . & ~0xfff);

    .data.rel.ro : ALIGN(16) {
        *(.data.rel.ro .data.rel.ro.*)
    } :data

    .dynamic : ALIGN(8) {
        *(.dynamic)
    } :data :dynamic

    .got : ALIGN(8) {
        *(.got .got.plt)
    } :data

    /* The RW load starts partway into its first page. Round outwards for
     * mprotect. Only NOBITS may follow, so the gap costs no file bytes. */
    . = ALIGN(0x1000);
    HIDDEN(__relro_end = .);

    .data : ALIGN(16) {
        *(.data .data.*)
    } :data
    ASSERT(SIZEOF(.data) == 0, "initialized mutable data would pad the RELRO page on disk")

    /* The 16-aligned alternate stack comes first, keeping the small mutable
     * globals together on one page instead of touching both ends of .bss. */
    .bss : ALIGN(16) {
        *(.bss SORT_BY_ALIGNMENT(.bss.*))
        *(COMMON)
    } :data
    HIDDEN(__rw_end = .);

    /DISCARD/ : {
        *(.eh_frame)
        *(.eh_frame_hdr)
        *(.gcc_except_table*)
        *(.comment)
        *(.note*)
        *(.interp)
        *(.plt*)
        *(.debug*)
    }
}
