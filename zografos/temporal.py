"""Optional v6 post-pass, using a single previous raw frame to bound ghosting."""

import moderngl as gl

SHADER = """
#version 450
layout(local_size_x=16,local_size_y=8) in;
layout(binding=0) uniform sampler2D currentFrame;
layout(binding=1) uniform sampler2D lastFrame;
layout(binding=2) uniform sampler2D inputFrame;
layout(rgba8,binding=0) writeonly uniform image2D enhanced;
layout(rgba8,binding=1) writeonly uniform image2D history;
uniform bool reset;
float Y(vec3 c){return dot(c,vec3(.299,.587,.114));}
float peak(vec3 c){return max(c.r,max(c.g,c.b));}
// A bright or dark stroke has opposite edge directions on its two sides.
float stroke(float y,float a,float b){
    return max(0.,max(min(y-a,y-b),min(a-y,b-y)));
}
void main(){
    ivec2 p=ivec2(gl_GlobalInvocationID.xy), size=imageSize(enhanced);
    if(any(greaterThanEqual(p,size))) return;
    vec2 uv=(vec2(p)+.5)/vec2(size);
    vec3 c=texelFetch(currentFrame,p,0).rgb;
    float s=Y(textureLod(inputFrame,uv,0.).rgb);
    imageStore(history,p,vec4(c,s));
    vec3 prev=reset?c:texelFetch(lastFrame,p,0).rgb;
    float y=Y(c), lo=y, hi=y, avg=0., delta=0.;
    const ivec2 axis[4]=ivec2[](ivec2(2,0),ivec2(-2,0),ivec2(0,2),ivec2(0,-2));
    for(int i=0;i<4;i++){
        ivec2 q=clamp(p+axis[i],ivec2(0),size-1);
        float n=Y(texelFetch(currentFrame,q,0).rgb);
        lo=min(lo,n);hi=max(hi,n);avg+=.25*n;
        if(!reset) delta+=.25*abs(n-Y(texelFetch(lastFrame,q,0).rgb));
    }
    // Infer narrow strokes from the original input, before both CNN passes.
    vec2 d=1.6/vec2(textureSize(inputFrame,0));
    float ink=max(stroke(s,Y(textureLod(inputFrame,uv+vec2(d.x,0),0.).rgb),
                           Y(textureLod(inputFrame,uv-vec2(d.x,0),0.).rgb)),
                  stroke(s,Y(textureLod(inputFrame,uv+vec2(0,d.y),0.).rgb),
                           Y(textureLod(inputFrame,uv-vec2(0,d.y),0.).rgb)));
    float mask=smoothstep(.075,.32,ink);
    // Reject motion, cuts, colour changes and contradictory fine detail.
    float trust=(1.-smoothstep(.012,.065,peak(abs(prev-c))))*
                (1.-smoothstep(.01,.047,delta));
    float ds=reset?0.:s-texelFetch(lastFrame,p,0).a;
    float dy=y-Y(prev);
    // Stabilize only excess luma changes over the bilinear input.
    float excess=max(0.,abs(dy)-abs(ds)-.003);
    float gate=(1.-smoothstep(.002,.013,abs(ds)))*smoothstep(.003,.014,excess);
    vec3 stable=c-sign(dy)*min(excess,.024)*.45*gate*trust*(1.-mask);
    // Suppress low-amplitude grain only on flat, locally quiet patches.
    float flatMask=(1.-smoothstep(.025,.09,hi-lo))*smoothstep(.002,.006,delta)*(1.-smoothstep(.01,.024,delta));
    if(flatMask>0. && !reset){
        float noise=0.;
        for(int i=0;i<4;i++){
            ivec2 q=clamp(p+axis[i]*5,ivec2(0),size-1);
            float diff=abs(Y(textureLod(inputFrame,(vec2(q)+.5)/vec2(size),0.).rgb)-texelFetch(lastFrame,q,0).a);
            noise+=smoothstep(.002,.006,diff)*(1.-smoothstep(.018,.04,diff));
        }
        stable=mix(stable,mix(c,prev,.42),smoothstep(1.5,3.,noise)*flatMask*trust*(1.-mask));
    }
    float detail=clamp(.23*(y-avg),-.045,.045);
    float target=clamp(y+detail,max(0.,lo-.012),min(1.,hi+.012));
    // Recover the input if a high-contrast stroke lost its core.
    if((s-y)*(s-avg)>0.) target+=clamp(s-target,-.07,.07)*.65;
    imageStore(enhanced,p,vec4(stable+mask*(target-y),1));
}
"""


def build(ctx, src, base):
    shader = ctx.compute_shader(SHADER)

    def texture():
        t = ctx.texture(base.size, 4, dtype="f1")
        t.repeat_x = t.repeat_y = False
        return t

    out, old, new = texture(), texture(), texture()
    first = True

    def run(reset=False):
        nonlocal old, new, first
        base.use(0)
        old.use(1)
        src.use(2)
        out.bind_to_image(0, read=False, write=True)
        new.bind_to_image(1, read=False, write=True)
        shader["reset"] = reset or first
        shader.run((base.width + 15) // 16, (base.height + 7) // 8)
        ctx.memory_barrier(gl.TEXTURE_FETCH_BARRIER_BIT)
        old, new = new, old
        first = False

    return run, out
