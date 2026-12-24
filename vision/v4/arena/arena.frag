#version 330
uniform vec3 lamps[6], emission[6], directions[6], eye;
uniform sampler2D lettering;
uniform int slot;
in vec3 position, n, data;
out vec4 fragment;
void main() {
    vec3 v=normalize(eye-position), N=normalize(n);
    if(dot(N,v)<0.) N=-N;
    bool diffuser=slot==0 && data.r<0.;
    bool front=slot==0 && data.r<.003 && !diffuser;
    bool trim=slot==0 && data.r>.099 && data.r<.101;
    vec3 base=data;
    float gloss=.001, exponent=38.;
    if(slot>0) {
        float rib=cos(6.*atan(data.x,data.z));
        float sleeve=smoothstep(33.,35.,data.y)*(1.-smoothstep(109.,112.,data.y));
        vec3 plastic=slot==1 ? vec3(.026,.028,.033) : vec3(.23,.24,.26);
        base=mix(vec3(.004,.005,.007),plastic,sleeve*(1.-smoothstep(.73,.81,rib)));
        gloss=data.y>115. ? .018 : .004;
        exponent=60.;
    } else if(diffuser) {
        base=vec3(.37,.39,.42);
        gloss=.009;
    } else if(front) {
        base=vec3(.00077,.00089,.00115);
        base*=1.+.92*(1.-smoothstep(.0001,.002,position.y));
        // Printed rib marking, fixed in CAD space, never in image coordinates.
        vec2 uv=vec2((position.x-.010)/.055,.5-position.z/.008);
        if(all(greaterThan(uv,vec2(0))) && all(lessThan(uv,vec2(1))))
            base+=vec3(.022)*texture(lettering,uv).r;
        gloss=.00024;
    } else if(trim) {
        gloss=.032; exponent=72.;
    } else if(data.r<.01) {
        base*=.33; gloss=.0025;
    }
    vec3 diffuse=vec3(.017,.023,.029),spec=vec3(0);
    for(int i=0;i<6;i++){
        vec3 ray=lamps[i]-position;
        vec3 L=normalize(ray);
        float wrap=i==1?.16:.08;
        vec3 flux=emission[i]*max(dot(-L,directions[i]),0.)/(dot(ray,ray)+.026);
        if(i==1 && position.y>.13 && position.z<.3) flux*=.33;
        if(i==1 && position.z<-.04) flux*=.58;
        diffuse+=flux*max(0.,(dot(N,L)+wrap)/(1.+wrap));
        spec+=flux*gloss*pow(max(0.,dot(N,normalize(L+v))),exponent);
    }
    // Broad strip reflection on the upper shroud and cartridge caps.
    vec3 r=reflect(-v,N);
    float strip=exp(-32.*pow(abs(r.z-.55),2.));
    if(!front && position.z<-.018) diffuse*=vec3(.48, .92, .71);
    vec3 radiance=base*diffuse+spec+gloss*strip*vec3(.8,.9,1.);
    if(slot==0 && data.r>2.) radiance=base;
    fragment=vec4(sqrt(radiance/(radiance+vec3(.43))),1.);
}
