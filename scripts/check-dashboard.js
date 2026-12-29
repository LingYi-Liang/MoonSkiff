// Exercise the inline script and all user choices without an external package.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync(process.argv[2]||"results/index.html","utf8").split('<script>')[1].split('</script>')[0];
let nodes=new Map(),click;
const dom={
  getElementById(id){if(!nodes.has(id))nodes.set(id,{setAttribute(n,v){this[n]=v}});return nodes.get(id)},
  addEventListener(name,fn){if(name==='click')click=fn}
};
vm.runInNewContext(source,{document:dom});
let n=0;
for(let mode of ['eager','graph']){
  click({target:{closest:()=>({id:mode,dataset:{}})}});
  for(let r of [1,2,3,4,6,8,12,16])for(let q of [1,2,4,6,8,12,16,24,32,48,64,96]){
    click({target:{closest:()=>({dataset:{r:String(r),q:String(q)}})}});
    let d=nodes.get('detail').innerHTML;
    assert.ok(d.includes('R = '+r+'　Q = '+q));
    assert.equal((nodes.get('matrix').innerHTML.match(/<button /g)||[]).length,96);
    assert.equal((nodes.get('matrix').innerHTML.match(/data-current="true"/g)||[]).length,1);
    for(let p of nodes.values())assert.ok(!/NaN|Infinity|undefined/.test((p.innerHTML||'')+(p.textContent||'')));
    n++;
  }
}
console.log('Verified',n,'selections in both dashboard modes.');
