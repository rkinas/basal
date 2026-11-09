// node --import ./test/no_lookbehind.mjs ...: a runtime without RegExp lookbehind (Safari before 16.4), where a
// pattern with (?<= or (?<! is a SyntaxError when it is built. Named groups, (?<name>...), still build.
const Native = RegExp;
const lookbehind = /\(\?<[=!]/;
const refuse = (args) => {
  const source = args[0] instanceof Native ? args[0].source : String(args[0]);
  if (lookbehind.test(source)) throw new SyntaxError(`Invalid regular expression: /${source}/: Invalid group`);
};
globalThis.RegExp = new Proxy(Native, {
  construct(target, args, newTarget) {
    refuse(args);
    return Reflect.construct(target, args, newTarget);
  },
  apply(target, self, args) {
    refuse(args);
    return Reflect.apply(target, self, args);
  },
});
