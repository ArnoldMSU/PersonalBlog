/* The package's compiled part is the plain C library, loaded with ctypes. Python's
 * build tools still expect an extension module to export its init function (the
 * Windows linker refuses one without it), so here is one that is never called. */
void *PyInit__lib(void) { return 0; }
