// node --import ./test/no_abort_helpers.mjs ...: a runtime without AbortSignal.any and AbortSignal.timeout (Safari before
// 17.4, Firefox before 124, older Workers and Deno).
delete AbortSignal.any;
delete AbortSignal.timeout;
