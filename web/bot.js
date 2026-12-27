importScripts('./pyodide.js');
const ready=(async()=>{
  const bundle=fetch('./arena.zip').then(r=>{if(!r.ok)throw Error('Missing engine');return r.arrayBuffer()});
  const py=await loadPyodide({indexURL:new URL('./',self.location.href).href});
  postMessage({status:'Preparing the chess engine…'});
  await py.loadPackage('numpy');
  py.unpackArchive(await bundle,'zip');
  const call=py.runPython('from bridge import call\ncall');
  postMessage({status:'All four models ready'});
  return call;
})().catch(e=>{console.error(e);postMessage({fail:'Engine unavailable. Refresh to retry.'})})
self.onmessage=async({data:{id,body}})=>{
 const call=await ready;
 if(!call)return;
 try{postMessage({id,result:JSON.parse(call(JSON.stringify(body)))})}
 catch(e){postMessage({id,error:String(e).split('\n').filter(Boolean).pop()})}
};
