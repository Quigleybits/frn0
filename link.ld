/* Minimal static PIE x86_64 Linux ELF linker script for frn0.
 *
 * Produces a position-independent static executable (ET_DYN with zero PT_INTERP
 * and zero DT_NEEDED) supporting full Linux kernel ASLR, exact AT_PHDR, and strict W^X:
 *   - Segment 0 (R E): ELF headers (FILEHDR PHDRS), .text, .rodata, .rela.dyn, .dynstr
 *   - Segment 1 (R W): .data.rel.ro, .dynamic, .got, .data, .bss (separate virtual page)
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

    .text : {
        *(.text._start)
        *(.text .text.*)
    } :text

    .rodata : ALIGN(16) {
        *(.rodata .rodata.*)
    } :text

    .rela.dyn : ALIGN(8) {
        PROVIDE_HIDDEN(__rela_dyn_start = .);
        *(.rela.dyn .rela.*)
        PROVIDE_HIDDEN(__rela_dyn_end = .);
    } :text

    .dynstr : {
        *(.dynstr)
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

    .data.rel.ro : ALIGN(16) {
        *(.data.rel.ro .data.rel.ro.*)
    } :data

    .dynamic : ALIGN(8) {
        *(.dynamic)
    } :data :dynamic

    .got : ALIGN(8) {
        *(.got .got.plt)
    } :data

    .data : ALIGN(16) {
        *(.data .data.*)
    } :data

    .bss : ALIGN(16) {
        *(.bss .bss.*)
        *(COMMON)
    } :data
    PROVIDE_HIDDEN(__rw_end = .);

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
