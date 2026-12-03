const fs=require('fs');
const katex=require('../site/assets/vendor/katex/katex.min.js');
const root=process.argv[2] || 'site';
let count=0;
const decode=s=>s.replace(/&amp;/g,'&').replace(/&lt;/g,'<').replace(/&gt;/g,'>').replace(/&#39;/g,"'").replace(/&quot;/g,'"');
for(const file of fs.readdirSync(root,{recursive:true}).filter(x=>x.endsWith('.html'))){
 const html=fs.readFileSync(root+'/'+file,'utf8');
 for(const match of html.matchAll(/<(span|div) class="arithmatex">([\s\S]*?)<\/\1>/g)){
  let text=decode(match[2].trim());
  if(text.startsWith('\\[')||text.startsWith('\\('))text=text.slice(2,-2);
  const rendered=katex.renderToString(text,{displayMode:match[1]==='div',throwOnError:true,strict:'error',trust:false});
  if(!rendered.includes('<math'))throw Error('Missing accessible MathML: '+file);
  count++;
 }
}
console.log('Rendered '+count+' equations with local KaTeX; all parse and include MathML.');
