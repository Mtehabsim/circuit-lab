// editor.api only installs the core editing commands. Register the Python
// workspace's editing features without loading unrelated language services.
import 'monaco-editor/features/codicon/register'
import 'monaco-editor/features/bracketMatching/register'
import 'monaco-editor/features/clipboard/register'
import 'monaco-editor/features/comment/register'
import 'monaco-editor/features/contextmenu/register'
import 'monaco-editor/features/cursorUndo/register'
import 'monaco-editor/features/find/register'
import 'monaco-editor/features/folding/register'
import 'monaco-editor/features/gotoLine/register'
import 'monaco-editor/features/indentation/register'
import 'monaco-editor/features/lineSelection/register'
import 'monaco-editor/features/linesOperations/register'
import 'monaco-editor/features/multicursor/register'
import 'monaco-editor/features/quickCommand/register'
import 'monaco-editor/features/smartSelect/register'
import 'monaco-editor/features/wordOperations/register'
import 'monaco-editor/features/wordPartOperations/register'

export function EditorShortcuts(){
  const mac = /Mac|iPhone|iPad/.test(navigator.platform)
  const mod = mac ? '⌘' : 'Ctrl'
  const alt = mac ? 'Option' : 'Alt'
  const copyLine = /Linux/.test(navigator.platform) ? 'Ctrl + Shift + Alt' : 'Shift + '+alt
  const shortcuts = [
    ['Indent / outdent', 'Tab / Shift + Tab'],
    ['Indent / outdent lines', mod+' + ] / '+mod+' + ['],
    ['Toggle Python comments', mod+' + /'],
    ['Move lines', alt+' + ↑ / ↓'],
    ['Duplicate lines', copyLine+' + ↑ / ↓'],
    ['Delete lines', mod+' + Shift + K'],
    ['Insert line below', mod+' + Enter'],
    ['Insert line above', mod+' + Shift + Enter'],
    ['Undo / redo', mod+' + Z / '+mod+' + Shift + Z'],
    ['Select next match', mod+' + D'],
    ['Select all matches', mod+' + Shift + L'],
    ['Select by word', (mac ? alt : mod)+' + Shift + ← / →'],
    ['Find', mod+' + F'],
    ['Replace', mac ? '⌘ + Option + F' : 'Ctrl + H'],
    ['Go to line', 'Ctrl + G'],
    ['Command palette', 'F1'],
    ['Run current cell or script', 'Shift + Enter'],
    ['Leave the editor', 'Esc then Tab'],
  ]
  return <dl className="shortcut-list">{shortcuts.map(([label,keys])=>
    <div key={label}><dt>{label}</dt><dd><kbd>{keys}</kbd></dd></div>
  )}</dl>
}
