export default [
  { ignores: ['node_modules/**', 'test-*/**', 'job-*/**'] },
  {
    files: ['**/*.mjs'],
    languageOptions: { globals: { Buffer: 'readonly', console: 'readonly', process: 'readonly' } },
    rules: {
      'eqeqeq': ['error', 'always'],
      'no-dupe-keys': 'error',
      'no-unreachable': 'error',
      'no-undef': 'error',
      'no-unused-vars': 'error',
      'no-eval': 'error',
      'no-implied-eval': 'error',
    },
  },
];